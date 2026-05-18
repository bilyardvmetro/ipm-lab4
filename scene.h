#pragma once

#include "core.h"

#include <optional>
#include <tuple>
#include <vector>

struct BvhNode {
    AABB bbox;
    int left = -1;
    int right = -1;
    int start = 0;
    int count = 0;

    bool is_leaf() const { return count > 0; }
};

class Scene {
public:
    Scene(std::vector<Material> materials, std::vector<Triangle> triangles);

    const Material& material(int index) const;
    const Triangle& triangle(int index) const;

    std::optional<HitRecord> intersect(
        const Ray& ray,
        double t_min = kEpsilon,
        double t_max = std::numeric_limits<double>::infinity()
    ) const;
    bool is_occluded(const Ray& ray, double max_distance) const;

    template <typename Rng>
    std::tuple<int, Vec3, double> sample_light(Rng& rng) const {
        if (light_triangle_indices_.empty()) {
            throw std::runtime_error("Scene contains no emissive triangles");
        }

        const double threshold = random_double(rng) * total_light_power_;
        const auto iterator = std::lower_bound(light_cdf_.begin(), light_cdf_.end(), threshold);
        const std::size_t index = static_cast<std::size_t>(std::distance(light_cdf_.begin(), iterator));
        const std::size_t clamped_index = std::min(index, light_triangle_indices_.size() - 1);
        const int triangle_index = light_triangle_indices_[clamped_index];

        const double previous = clamped_index == 0 ? 0.0 : light_cdf_[clamped_index - 1];
        const double triangle_probability = (light_cdf_[clamped_index] - previous) / total_light_power_;

        const double sqrt_r1 = std::sqrt(random_double(rng));
        const double r2 = random_double(rng);
        const double bary0 = 1.0 - sqrt_r1;
        const double bary1 = sqrt_r1 * (1.0 - r2);
        const double bary2 = sqrt_r1 * r2;

        const Triangle& tri = triangles_[triangle_index];
        const Vec3 point = tri.v0 * bary0 + tri.v1 * bary1 + tri.v2 * bary2;
        const double pdf_area = triangle_probability / tri.area;
        return {triangle_index, point, pdf_area};
    }

private:
    std::vector<Material> materials_;
    std::vector<Triangle> triangles_;
    std::vector<int> triangle_indices_;
    std::vector<BvhNode> bvh_nodes_;
    std::vector<int> light_triangle_indices_;
    std::vector<double> light_cdf_;
    double total_light_power_ = 0.0;

    void build_lights();
    void build_bvh();
    int build_bvh_node(int begin, int end);
    std::optional<HitRecord> intersect_triangle(const Ray& ray, int triangle_index, double t_min, double t_max) const;
    void intersect_bvh(
        int node_index,
        const Ray& ray,
        double t_min,
        double t_max,
        std::optional<HitRecord>& best_hit
    ) const;
};
