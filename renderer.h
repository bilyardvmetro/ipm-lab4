#pragma once

#include "core.h"
#include "scene.h"

#include <cstdint>
#include <filesystem>
#include <vector>

namespace fs = std::filesystem;

struct RenderOutput {
    int width = 0;
    int height = 0;
    std::vector<Vec3> image;
    std::vector<Vec3> direct;
    std::vector<Vec3> secondary;
    std::vector<double> depth;
    std::vector<Vec3> normal;
    std::vector<int> object_index;
};

RenderOutput render(
    const Scene& scene,
    const Camera& camera,
    const RenderSettings& settings,
    std::uint64_t seed,
    int thread_count
);

std::vector<Vec3> apply_bilateral_filter(const RenderOutput& render_output, const BilateralFilterSettings& settings);
double normalization_scale(const std::vector<Vec3>& image, const PostProcessSettings& postprocess);
void write_ppm(const fs::path& path, const std::vector<Vec3>& image, int width, int height, const PostProcessSettings& postprocess);
