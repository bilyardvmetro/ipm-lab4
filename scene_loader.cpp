#include "scene_loader.h"

#include "json_utils.h"

#include <cmath>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <map>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

Vec3 vec3_from_json(const JsonValue& value) {
    const auto& array = value.as_array();
    if (array.size() != 3) {
        throw std::runtime_error("Expected 3 numbers for Vec3");
    }
    return {array[0].as_number(), array[1].as_number(), array[2].as_number()};
}

double number_or_default(const JsonValue::Object& object, const std::string& key, double fallback) {
    auto iterator = object.find(key);
    return iterator == object.end() ? fallback : iterator->second.as_number();
}

bool bool_or_default(const JsonValue::Object& object, const std::string& key, bool fallback) {
    auto iterator = object.find(key);
    return iterator == object.end() ? fallback : iterator->second.as_bool();
}

std::string string_or_default(const JsonValue::Object& object, const std::string& key, const std::string& fallback) {
    auto iterator = object.find(key);
    return iterator == object.end() ? fallback : iterator->second.as_string();
}

Vec3 vec3_or_default(const JsonValue::Object& object, const std::string& key, const Vec3& fallback) {
    auto iterator = object.find(key);
    return iterator == object.end() ? fallback : vec3_from_json(iterator->second);
}

Vec3 parse_scale(const JsonValue& value) {
    if (value.is_number()) {
        const double scale = value.as_number();
        return {scale, scale, scale};
    }
    return vec3_from_json(value);
}

Vec3 rotate_vector(const Vec3& vector, const Vec3& rotation_degrees) {
    const double x_angle = rotation_degrees.x * kPi / 180.0;
    const double y_angle = rotation_degrees.y * kPi / 180.0;
    const double z_angle = rotation_degrees.z * kPi / 180.0;

    double x = vector.x;
    double y = vector.y;
    double z = vector.z;

    const double cos_x = std::cos(x_angle);
    const double sin_x = std::sin(x_angle);
    {
        const double new_y = y * cos_x - z * sin_x;
        const double new_z = y * sin_x + z * cos_x;
        y = new_y;
        z = new_z;
    }

    const double cos_y = std::cos(y_angle);
    const double sin_y = std::sin(y_angle);
    {
        const double new_x = x * cos_y + z * sin_y;
        const double new_z = -x * sin_y + z * cos_y;
        x = new_x;
        z = new_z;
    }

    const double cos_z = std::cos(z_angle);
    const double sin_z = std::sin(z_angle);
    {
        const double new_x = x * cos_z - y * sin_z;
        const double new_y = x * sin_z + y * cos_z;
        x = new_x;
        y = new_y;
    }

    return {x, y, z};
}

Vec3 transform_vertex(const Vec3& vertex, const Vec3& scale, const Vec3& rotation, const Vec3& translation) {
    return rotate_vector(vertex * scale, rotation) + translation;
}

std::vector<Triangle> triangulate_quad(const std::vector<Vec3>& points, int material_index, int object_index) {
    if (points.size() != 4) {
        throw std::runtime_error("Quad requires exactly 4 points");
    }
    return {
        Triangle::from_vertices(points[0], points[1], points[2], material_index, object_index),
        Triangle::from_vertices(points[0], points[2], points[3], material_index, object_index),
    };
}

std::vector<Triangle> build_box(const Vec3& minimum, const Vec3& maximum, int material_index, int object_index) {
    const double x0 = minimum.x;
    const double y0 = minimum.y;
    const double z0 = minimum.z;
    const double x1 = maximum.x;
    const double y1 = maximum.y;
    const double z1 = maximum.z;

    const Vec3 p000{x0, y0, z0};
    const Vec3 p001{x0, y0, z1};
    const Vec3 p010{x0, y1, z0};
    const Vec3 p011{x0, y1, z1};
    const Vec3 p100{x1, y0, z0};
    const Vec3 p101{x1, y0, z1};
    const Vec3 p110{x1, y1, z0};
    const Vec3 p111{x1, y1, z1};

    std::vector<Triangle> triangles;
    const std::vector<std::vector<Vec3>> faces = {
        {p001, p101, p111, p011},
        {p100, p000, p010, p110},
        {p000, p001, p011, p010},
        {p101, p100, p110, p111},
        {p010, p011, p111, p110},
        {p000, p100, p101, p001},
    };

    for (const auto& face : faces) {
        auto face_triangles = triangulate_quad(face, material_index, object_index);
        triangles.insert(triangles.end(), face_triangles.begin(), face_triangles.end());
    }
    return triangles;
}

std::vector<Triangle> load_obj_triangles(
    const fs::path& obj_path,
    int material_index,
    int object_index,
    const fs::path& scene_path,
    const Vec3& scale,
    const Vec3& rotation,
    const Vec3& translation
) {
    const fs::path resolved_obj = obj_path.is_absolute() ? obj_path : scene_path.parent_path() / obj_path;
    std::ifstream input(resolved_obj);
    if (!input) {
        throw std::runtime_error("Failed to open OBJ file: " + resolved_obj.string());
    }

    std::vector<Vec3> vertices;
    std::vector<Triangle> triangles;
    std::string line;

    while (std::getline(input, line)) {
        if (line.empty() || line[0] == '#') {
            continue;
        }

        std::istringstream stream(line);
        std::string tag;
        stream >> tag;
        if (tag == "v") {
            double x = 0.0;
            double y = 0.0;
            double z = 0.0;
            stream >> x >> y >> z;
            vertices.push_back(transform_vertex({x, y, z}, scale, rotation, translation));
        } else if (tag == "f") {
            std::vector<int> face_indices;
            std::string token;
            while (stream >> token) {
                const std::size_t slash = token.find('/');
                const std::string raw_index = slash == std::string::npos ? token : token.substr(0, slash);
                int index = std::stoi(raw_index);
                if (index < 0) {
                    index = static_cast<int>(vertices.size()) + index + 1;
                }
                face_indices.push_back(index - 1);
            }

            if (face_indices.size() < 3) {
                continue;
            }

            const Vec3 origin = vertices.at(face_indices[0]);
            for (std::size_t i = 1; i + 1 < face_indices.size(); ++i) {
                triangles.push_back(
                    Triangle::from_vertices(
                        origin,
                        vertices.at(face_indices[i]),
                        vertices.at(face_indices[i + 1]),
                        material_index,
                        object_index
                    )
                );
            }
        }
    }

    return triangles;
}

}  // namespace

SceneDescription load_scene_description(const fs::path& scene_path, const CliOptions& options) {
    const JsonValue root = parse_json_file(scene_path);
    const auto& object = root.as_object();
    const auto& materials_json = object.at("materials").as_object();
    const auto& objects_json = object.at("objects").as_array();
    const auto& camera_json = object.at("camera").as_object();
    const auto& render_json = object.at("render").as_object();
    const JsonValue::Object empty_postprocess;
    const auto& post_json = object.count("postprocess") > 0 ? object.at("postprocess").as_object() : empty_postprocess;

    std::vector<Material> materials;
    materials.reserve(materials_json.size());
    std::map<std::string, int> material_indices;
    int material_index = 0;
    for (const auto& [name, value] : materials_json) {
        const auto& material_json = value.as_object();
        Material material{
            name,
            vec3_or_default(material_json, "diffuse", kBlack),
            vec3_or_default(material_json, "mirror", kBlack),
            vec3_or_default(material_json, "emission", kBlack),
        };
        material.validate();
        materials.push_back(material);
        material_indices[name] = material_index++;
    }

    std::vector<Triangle> triangles;
    for (std::size_t object_index = 0; object_index < objects_json.size(); ++object_index) {
        const JsonValue& object_value = objects_json[object_index];
        const auto& entry = object_value.as_object();
        const std::string material_name = entry.at("material").as_string();
        auto iterator = material_indices.find(material_name);
        if (iterator == material_indices.end()) {
            throw std::runtime_error("Unknown material: " + material_name);
        }
        const int current_material_index = iterator->second;
        const std::string type = entry.at("type").as_string();

        if (type == "triangle") {
            const auto& points_json = entry.at("points").as_array();
            if (points_json.size() != 3) {
                throw std::runtime_error("Triangle requires exactly 3 points");
            }
            triangles.push_back(
                Triangle::from_vertices(
                    vec3_from_json(points_json[0]),
                    vec3_from_json(points_json[1]),
                    vec3_from_json(points_json[2]),
                    current_material_index,
                    static_cast<int>(object_index)
                )
            );
        } else if (type == "quad") {
            std::vector<Vec3> points;
            for (const JsonValue& point : entry.at("points").as_array()) {
                points.push_back(vec3_from_json(point));
            }
            auto quad_triangles = triangulate_quad(points, current_material_index, static_cast<int>(object_index));
            triangles.insert(triangles.end(), quad_triangles.begin(), quad_triangles.end());
        } else if (type == "box") {
            auto box_triangles = build_box(
                vec3_from_json(entry.at("min")),
                vec3_from_json(entry.at("max")),
                current_material_index,
                static_cast<int>(object_index)
            );
            triangles.insert(triangles.end(), box_triangles.begin(), box_triangles.end());
        } else if (type == "obj") {
            const Vec3 scale = entry.count("scale") > 0 ? parse_scale(entry.at("scale")) : Vec3{1.0, 1.0, 1.0};
            const Vec3 rotation = entry.count("rotate") > 0 ? vec3_from_json(entry.at("rotate")) : Vec3{0.0, 0.0, 0.0};
            const Vec3 translation =
                entry.count("translate") > 0 ? vec3_from_json(entry.at("translate")) : Vec3{0.0, 0.0, 0.0};
            auto obj_triangles = load_obj_triangles(
                entry.at("path").as_string(),
                current_material_index,
                static_cast<int>(object_index),
                scene_path,
                scale,
                rotation,
                translation
            );
            triangles.insert(triangles.end(), obj_triangles.begin(), obj_triangles.end());
        } else {
            throw std::runtime_error("Unsupported object type: " + type);
        }
    }

    const int width = options.width.value_or(static_cast<int>(render_json.at("width").as_number()));
    const int height = options.height.value_or(static_cast<int>(render_json.at("height").as_number()));
    const int samples_per_pixel =
        options.samples_per_pixel.value_or(static_cast<int>(render_json.at("samples_per_pixel").as_number()));
    const int max_depth = options.max_depth.value_or(static_cast<int>(number_or_default(render_json, "max_depth", 8.0)));
    const int russian_roulette_depth = options.russian_roulette_depth.value_or(
        static_cast<int>(number_or_default(render_json, "russian_roulette_depth", 3.0))
    );

    Camera camera{
        vec3_from_json(camera_json.at("eye")),
        vec3_from_json(camera_json.at("look_at")),
        vec3_or_default(camera_json, "up", {0.0, 1.0, 0.0}),
        camera_json.at("fov_degrees").as_number(),
        width,
        height,
    };

    RenderSettings render_settings{
        width,
        height,
        samples_per_pixel,
        max_depth,
        russian_roulette_depth,
        vec3_or_default(render_json, "background", kBlack),
    };

    PostProcessSettings postprocess{
        string_or_default(post_json, "normalization", "max"),
        number_or_default(post_json, "gamma", 2.2),
        number_or_default(post_json, "exposure", 1.0),
        number_or_default(post_json, "fixed_scale", 1.0),
    };

    const JsonValue::Object empty_filter;
    const auto& filter_json =
        post_json.count("bilateral_filter") > 0 ? post_json.at("bilateral_filter").as_object() : empty_filter;
    postprocess.bilateral_filter = {
        bool_or_default(filter_json, "enabled", false),
        options.filter_radius.value_or(static_cast<int>(number_or_default(filter_json, "radius", 1.0))),
        number_or_default(filter_json, "sigma_spatial", 1.0),
        number_or_default(filter_json, "sigma_luminance", 0.2),
        number_or_default(filter_json, "sigma_depth", 0.1),
        number_or_default(filter_json, "sigma_normal", 0.25),
        string_or_default(filter_json, "target", "secondary"),
    };
    if (options.filter_radius.has_value()) {
        postprocess.bilateral_filter.enabled = *options.filter_radius > 0;
    }

    return {materials, triangles, camera, render_settings, postprocess};
}

CliOptions parse_args(int argc, char** argv) {
    CliOptions options;
    for (int i = 1; i < argc; ++i) {
        const std::string argument = argv[i];

        auto require_value = [&](const std::string& name) -> std::string {
            if (i + 1 >= argc) {
                throw std::runtime_error("Missing value for " + name);
            }
            return argv[++i];
        };

        if (argument == "--scene") {
            options.scene_path = require_value(argument);
        } else if (argument == "--output") {
            options.output_path = require_value(argument);
        } else if (argument == "--width") {
            options.width = std::stoi(require_value(argument));
        } else if (argument == "--height") {
            options.height = std::stoi(require_value(argument));
        } else if (argument == "--spp") {
            options.samples_per_pixel = std::stoi(require_value(argument));
        } else if (argument == "--max-depth") {
            options.max_depth = std::stoi(require_value(argument));
        } else if (argument == "--rr-depth") {
            options.russian_roulette_depth = std::stoi(require_value(argument));
        } else if (argument == "--filter-radius") {
            options.filter_radius = std::stoi(require_value(argument));
        } else if (argument == "--seed") {
            options.seed = static_cast<std::uint64_t>(std::stoull(require_value(argument)));
        } else if (argument == "--threads") {
            options.threads = std::stoi(require_value(argument));
        } else if (argument == "--help" || argument == "-h") {
            std::cout
                << "Usage: ./path_tracer --scene scene_cornell.json --output render.ppm [options]\n"
                << "Options:\n"
                << "  --width N       Override image width\n"
                << "  --height N      Override image height\n"
                << "  --spp N         Override samples per pixel\n"
                << "  --max-depth N   Override maximum path depth\n"
                << "  --rr-depth N    Override Russian roulette start depth\n"
                << "  --filter-radius N Enable bilateral filter with radius N (0 disables it)\n"
                << "  --seed N        Set RNG seed\n"
                << "  --threads N     Force worker thread count\n";
            std::exit(0);
        } else {
            throw std::runtime_error("Unknown argument: " + argument);
        }
    }
    return options;
}
