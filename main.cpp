#include "renderer.h"
#include "scene.h"
#include "scene_loader.h"

#include <exception>
#include <filesystem>
#include <iostream>

namespace fs = std::filesystem;

int main(int argc, char** argv) {
    try {
        const CliOptions options = parse_args(argc, argv);
        const fs::path scene_path = fs::absolute(options.scene_path);
        const fs::path output_path = fs::absolute(options.output_path);

        const SceneDescription description = load_scene_description(scene_path, options);
        Scene scene(description.materials, description.triangles);

        std::cerr << "Rendering scene " << scene_path.filename().string()
                  << ": " << description.render.width << "x" << description.render.height
                  << ", " << description.render.samples_per_pixel << " spp"
                  << ", max depth " << description.render.max_depth << '\n';

        const auto render_output = render(scene, description.camera, description.render, options.seed, options.threads);
        if (description.postprocess.bilateral_filter.enabled && description.postprocess.bilateral_filter.radius > 0) {
            std::cerr << "Applying bilateral filter: radius "
                      << description.postprocess.bilateral_filter.radius
                      << ", target " << description.postprocess.bilateral_filter.target << '\n';
        }
        const auto image = apply_bilateral_filter(render_output, description.postprocess.bilateral_filter);
        write_ppm(output_path, image, description.render.width, description.render.height, description.postprocess);
        std::cerr << "Saved image to " << output_path.string() << '\n';
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "Error: " << error.what() << '\n';
        return 1;
    }
}
