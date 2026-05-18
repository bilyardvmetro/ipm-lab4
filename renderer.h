#pragma once

#include "core.h"
#include "scene.h"

#include <cstdint>
#include <filesystem>
#include <vector>

namespace fs = std::filesystem;

std::vector<Vec3> render(
    const Scene& scene,
    const Camera& camera,
    const RenderSettings& settings,
    std::uint64_t seed,
    int thread_count
);

double normalization_scale(const std::vector<Vec3>& image, const PostProcessSettings& postprocess);
void write_ppm(const fs::path& path, const std::vector<Vec3>& image, int width, int height, const PostProcessSettings& postprocess);
