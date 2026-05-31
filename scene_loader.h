#pragma once

#include "core.h"

#include <cstdint>
#include <filesystem>
#include <optional>
#include <vector>

namespace fs = std::filesystem;

struct SceneDescription {
    std::vector<Material> materials;
    std::vector<Triangle> triangles;
    Camera camera;
    RenderSettings render;
    PostProcessSettings postprocess;
};

struct CliOptions {
    fs::path scene_path = "scene_cornell.json";
    fs::path output_path = "render.ppm";
    std::optional<int> width;
    std::optional<int> height;
    std::optional<int> samples_per_pixel;
    std::optional<int> max_depth;
    std::optional<int> russian_roulette_depth;
    std::optional<int> filter_radius;
    std::uint64_t seed = 42;
    int threads = 0;
};

SceneDescription load_scene_description(const fs::path& scene_path, const CliOptions& options);
CliOptions parse_args(int argc, char** argv);
