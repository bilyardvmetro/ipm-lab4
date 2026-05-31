#include "renderer.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <iomanip>
#include <fstream>
#include <iostream>
#include <thread>

namespace {

struct TraceResult {
    Vec3 direct = kBlack;
    Vec3 secondary = kBlack;

    Vec3 radiance() const {
        return direct + secondary;
    }
};

struct PrimarySurface {
    double depth = 0.0;
    Vec3 normal = kBlack;
    int object_index = -1;
};

void add_contribution(TraceResult& result, int depth, const Vec3& contribution) {
    if (depth == 0) {
        result.direct += contribution;
    } else {
        result.secondary += contribution;
    }
}

PrimarySurface first_surface(const Scene& scene, const Ray& ray) {
    const auto hit = scene.intersect(ray);
    if (!hit.has_value()) {
        return {};
    }
    return {hit->t, hit->shading_normal, hit->object_index};
}

double gaussian_weight(double squared_distance, double sigma) {
    if (sigma <= 0.0) {
        return squared_distance <= 1e-12 ? 1.0 : 0.0;
    }
    return std::exp(-squared_distance / (2.0 * sigma * sigma));
}

template <typename Rng>
Vec3 estimate_direct_light(const Scene& scene, const HitRecord& hit, Rng& rng) {
    const Material& material = scene.material(hit.material_index);
    if (material.diffuse.max_component() <= 0.0) {
        return kBlack;
    }

    auto [light_triangle_index, light_point, pdf_area] = scene.sample_light(rng);
    const Vec3 to_light = light_point - hit.position;
    const double distance_sq = to_light.dot(to_light);
    if (distance_sq <= kEpsilon) {
        return kBlack;
    }

    const double distance = std::sqrt(distance_sq);
    const Vec3 wi = to_light / distance;
    const double cos_surface = hit.shading_normal.dot(wi);
    if (cos_surface <= 0.0) {
        return kBlack;
    }

    const Ray shadow_ray{hit.position + hit.shading_normal * kEpsilon, wi};
    if (scene.is_occluded(shadow_ray, distance)) {
        return kBlack;
    }

    const Triangle& light_triangle = scene.triangle(light_triangle_index);
    const Vec3 light_normal = light_triangle.geometric_normal;
    const double cos_light = light_normal.dot(-wi);
    if (cos_light <= 0.0) {
        return kBlack;
    }

    const Material& light_material = scene.material(light_triangle.material_index);
    const Vec3 bsdf = material.diffuse / kPi;
    const double geometry = (cos_surface * cos_light) / distance_sq;
    return bsdf * light_material.emission * (geometry / pdf_area);
}

template <typename Rng>
TraceResult trace_ray(const Scene& scene, Ray ray, const RenderSettings& settings, Rng& rng) {
    TraceResult result;
    Vec3 throughput = kWhite;
    bool specular_bounce = true;

    for (int depth = 0; depth < settings.max_depth; ++depth) {
        const auto hit = scene.intersect(ray);
        if (!hit.has_value()) {
            add_contribution(result, depth, throughput * settings.background);
            break;
        }

        const Material& material = scene.material(hit->material_index);
        if (material.is_light() && specular_bounce) {
            add_contribution(result, depth, throughput * material.emission);
        }

        add_contribution(result, depth, throughput * estimate_direct_light(scene, *hit, rng));

        const double diffuse_strength = std::max(0.0, luminance(material.diffuse));
        const double mirror_strength = std::max(0.0, luminance(material.mirror));
        const double total_strength = diffuse_strength + mirror_strength;
        if (total_strength <= 0.0) {
            break;
        }

        const double diffuse_probability = diffuse_strength > 0.0 ? diffuse_strength / total_strength : 0.0;
        const bool choose_diffuse = diffuse_probability > 0.0 && random_double(rng) < diffuse_probability;

        Vec3 new_direction;
        if (choose_diffuse) {
            new_direction = cosine_sample_hemisphere(hit->shading_normal, rng);
            throughput = throughput * (material.diffuse / diffuse_probability);
            specular_bounce = false;
        } else {
            const double mirror_probability = 1.0 - diffuse_probability;
            if (mirror_probability <= 0.0) {
                break;
            }
            new_direction = reflect(ray.direction, hit->shading_normal);
            throughput = throughput * (material.mirror / mirror_probability);
            specular_bounce = true;
        }

        if (throughput.max_component() <= 0.0) {
            break;
        }

        if (depth >= settings.russian_roulette_depth) {
            const double survival_probability = std::min(0.95, std::max(0.05, throughput.max_component()));
            if (random_double(rng) > survival_probability) {
                break;
            }
            throughput = throughput / survival_probability;
        }

        ray = {hit->position + hit->shading_normal * kEpsilon, new_direction};
    }

    return result;
}

}  // namespace

RenderOutput render(
    const Scene& scene,
    const Camera& camera,
    const RenderSettings& settings,
    std::uint64_t seed,
    int thread_count
) {
    const std::size_t pixel_count = static_cast<std::size_t>(settings.width) * static_cast<std::size_t>(settings.height);
    RenderOutput output{
        settings.width,
        settings.height,
        std::vector<Vec3>(pixel_count, kBlack),
        std::vector<Vec3>(pixel_count, kBlack),
        std::vector<Vec3>(pixel_count, kBlack),
        std::vector<double>(pixel_count, 0.0),
        std::vector<Vec3>(pixel_count, kBlack),
        std::vector<int>(pixel_count, -1),
    };
    std::vector<std::uint64_t> row_seeds(static_cast<std::size_t>(settings.height));
    std::mt19937_64 seed_rng(seed);
    for (std::uint64_t& row_seed : row_seeds) {
        row_seed = seed_rng();
    }

    const int threads =
        thread_count > 0 ? thread_count : static_cast<int>(std::max(1u, std::thread::hardware_concurrency()));
    std::atomic<int> next_row{0};
    std::atomic<int> rows_done{0};

    auto worker = [&](int worker_index) {
        while (true) {
            const int y = next_row.fetch_add(1);
            if (y >= settings.height) {
                break;
            }

            std::mt19937_64 rng(
                row_seeds[static_cast<std::size_t>(y)] ^ (static_cast<std::uint64_t>(worker_index) << 32)
            );
            for (int x = 0; x < settings.width; ++x) {
                TraceResult pixel_result;
                for (int sample = 0; sample < settings.samples_per_pixel; ++sample) {
                    const double pixel_x = static_cast<double>(x) + random_double(rng);
                    const double pixel_y = static_cast<double>(y) + random_double(rng);
                    const Ray ray = camera.generate_ray(pixel_x, pixel_y);
                    const TraceResult sample_result = trace_ray(scene, ray, settings, rng);
                    pixel_result.direct += sample_result.direct;
                    pixel_result.secondary += sample_result.secondary;
                }
                const std::size_t index =
                    static_cast<std::size_t>(y) * static_cast<std::size_t>(settings.width) + static_cast<std::size_t>(x);
                output.direct[index] = pixel_result.direct / static_cast<double>(settings.samples_per_pixel);
                output.secondary[index] = pixel_result.secondary / static_cast<double>(settings.samples_per_pixel);
                output.image[index] = pixel_result.radiance() / static_cast<double>(settings.samples_per_pixel);

                const PrimarySurface surface =
                    first_surface(scene, camera.generate_ray(static_cast<double>(x) + 0.5, static_cast<double>(y) + 0.5));
                output.depth[index] = surface.depth;
                output.normal[index] = surface.normal;
                output.object_index[index] = surface.object_index;
            }
            rows_done.fetch_add(1);
        }
    };

    const auto start = std::chrono::steady_clock::now();
    std::vector<std::thread> workers;
    workers.reserve(static_cast<std::size_t>(threads));
    for (int i = 0; i < threads; ++i) {
        workers.emplace_back(worker, i);
    }

    while (rows_done.load() < settings.height) {
        using namespace std::chrono_literals;
        std::this_thread::sleep_for(200ms);
        const int done = rows_done.load();
        const double progress = done > 0 ? static_cast<double>(done) / static_cast<double>(settings.height) : 0.0;
        const auto elapsed = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
        const double eta = progress > 0.0 ? elapsed / progress - elapsed : 0.0;
        std::cerr << "\rRendered " << done << "/" << settings.height << " rows ("
                  << std::fixed << std::setprecision(1) << progress * 100.0 << "%), elapsed "
                  << std::setprecision(1) << elapsed << "s, ETA " << eta << "s" << std::flush;
    }

    for (std::thread& thread : workers) {
        thread.join();
    }
    std::cerr << "\rRendered " << settings.height << "/" << settings.height << " rows (100.0%), done.          \n";
    return output;
}

std::vector<Vec3> apply_bilateral_filter(const RenderOutput& render_output, const BilateralFilterSettings& settings) {
    if (!settings.enabled || settings.radius <= 0) {
        return render_output.image;
    }

    if (settings.target != "secondary" && settings.target != "all") {
        throw std::runtime_error("Unsupported bilateral filter target: " + settings.target);
    }

    const std::size_t pixel_count = render_output.image.size();
    if (
        render_output.direct.size() != pixel_count || render_output.secondary.size() != pixel_count ||
        render_output.depth.size() != pixel_count || render_output.normal.size() != pixel_count ||
        render_output.object_index.size() != pixel_count
    ) {
        throw std::runtime_error("Render buffers have inconsistent sizes");
    }

    if (
        render_output.width <= 0 || render_output.height <= 0 ||
        static_cast<std::size_t>(render_output.width) * static_cast<std::size_t>(render_output.height) != pixel_count
    ) {
        throw std::runtime_error("Render output has invalid dimensions");
    }
    const int width = render_output.width;
    const int height = render_output.height;

    const std::vector<Vec3>& source = settings.target == "all" ? render_output.image : render_output.secondary;
    std::vector<Vec3> filtered_source(pixel_count, kBlack);

    for (int y = 0; y < height; ++y) {
        for (int x = 0; x < width; ++x) {
            const std::size_t center = static_cast<std::size_t>(y) * static_cast<std::size_t>(width) + static_cast<std::size_t>(x);
            const int center_object = render_output.object_index[center];
            if (center_object < 0) {
                filtered_source[center] = source[center];
                continue;
            }

            Vec3 weighted_sum = kBlack;
            double weight_sum = 0.0;
            const double center_luminance = luminance(source[center]);

            for (int dy = -settings.radius; dy <= settings.radius; ++dy) {
                const int yy = y + dy;
                if (yy < 0 || yy >= height) {
                    continue;
                }
                for (int dx = -settings.radius; dx <= settings.radius; ++dx) {
                    const int xx = x + dx;
                    if (xx < 0 || xx >= width) {
                        continue;
                    }

                    const std::size_t sample =
                        static_cast<std::size_t>(yy) * static_cast<std::size_t>(width) + static_cast<std::size_t>(xx);
                    if (render_output.object_index[sample] != center_object) {
                        continue;
                    }

                    const double spatial_sq = static_cast<double>(dx * dx + dy * dy);
                    const double depth_delta = render_output.depth[sample] - render_output.depth[center];
                    const Vec3 normal_delta = render_output.normal[sample] - render_output.normal[center];
                    const double luminance_delta = luminance(source[sample]) - center_luminance;

                    const double spatial_weight = gaussian_weight(spatial_sq, settings.sigma_spatial);
                    const double depth_weight = gaussian_weight(depth_delta * depth_delta, settings.sigma_depth);
                    const double normal_weight = gaussian_weight(normal_delta.dot(normal_delta), settings.sigma_normal);
                    const double luminance_weight =
                        gaussian_weight(luminance_delta * luminance_delta, settings.sigma_luminance);
                    const double weight = spatial_weight * depth_weight * normal_weight * luminance_weight;

                    weighted_sum += source[sample] * weight;
                    weight_sum += weight;
                }
            }

            filtered_source[center] = weight_sum > 0.0 ? weighted_sum / weight_sum : source[center];
        }
    }

    if (settings.target == "all") {
        return filtered_source;
    }

    std::vector<Vec3> result(pixel_count, kBlack);
    for (std::size_t i = 0; i < pixel_count; ++i) {
        result[i] = render_output.direct[i] + filtered_source[i];
    }
    return result;
}

double normalization_scale(const std::vector<Vec3>& image, const PostProcessSettings& postprocess) {
    if (postprocess.normalization == "fixed") {
        return postprocess.fixed_scale;
    }
    if (image.empty()) {
        return 1.0;
    }

    if (postprocess.normalization == "max") {
        double peak = 0.0;
        for (const Vec3& pixel : image) {
            peak = std::max(peak, pixel.max_component());
        }
        return peak > 0.0 ? 1.0 / peak : 1.0;
    }

    if (postprocess.normalization == "mean0.5") {
        double sum = 0.0;
        for (const Vec3& pixel : image) {
            sum += luminance(pixel);
        }
        const double mean = sum / static_cast<double>(image.size());
        return mean > 0.0 ? 0.5 / mean : 1.0;
    }

    throw std::runtime_error("Unsupported normalization mode: " + postprocess.normalization);
}

void write_ppm(
    const fs::path& path,
    const std::vector<Vec3>& image,
    int width,
    int height,
    const PostProcessSettings& postprocess
) {
    std::ofstream output(path, std::ios::binary);
    if (!output) {
        throw std::runtime_error("Failed to open output file: " + path.string());
    }

    const double scale = normalization_scale(image, postprocess) * postprocess.exposure;
    output << "P6\n" << width << ' ' << height << "\n255\n";

    for (const Vec3& pixel : image) {
        const Vec3 mapped = (pixel * scale).clamp(0.0, 1.0);
        const Vec3 gamma_corrected{
            std::pow(mapped.x, 1.0 / postprocess.gamma),
            std::pow(mapped.y, 1.0 / postprocess.gamma),
            std::pow(mapped.z, 1.0 / postprocess.gamma),
        };

        const unsigned char bytes[3] = {
            static_cast<unsigned char>(std::clamp(gamma_corrected.x * 255.0 + 0.5, 0.0, 255.0)),
            static_cast<unsigned char>(std::clamp(gamma_corrected.y * 255.0 + 0.5, 0.0, 255.0)),
            static_cast<unsigned char>(std::clamp(gamma_corrected.z * 255.0 + 0.5, 0.0, 255.0)),
        };
        output.write(reinterpret_cast<const char*>(bytes), sizeof(bytes));
    }
}
