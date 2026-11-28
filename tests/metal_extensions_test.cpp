#include "metal_algorithms.hpp"
#include "metal_cases.hpp"
#include "metal_utils.hpp"
#include <iostream>
#include <random>

void verify(const MetalCase& test, const Image& image, const Image& output, const MetalProcessor& gpu) {
    const Image reference = metalCPUReference(test, image);
    if (test.algorithm == Algorithm::Otsu || test.algorithm == Algorithm::MultiOtsu) {
        checkMetalSegmentation(test, image, output, gpu.thresholds());
    } else if (metalDifference(reference, output).pixels != 0) {
        throw std::runtime_error(test.name + " differs from CPU");
    }
    const double time = gpu.kernelTimeUs();
    if (time < 0 || gpu.kernelTimeUs() != time) throw std::runtime_error("Invalid timestamp profiling");
}

int main() {
    try {
        std::mt19937 random(20261126);
        std::size_t checked = 0;
        auto cases = metalCases(false);
        Parameters p;
        p.localTiles = false;
        cases.push_back({"region_pixel", Algorithm::RegionGrowing, p});
        p = Parameters{};
        p.cannyComponents = false;
        cases.push_back({"canny_tiles", Algorithm::Canny, p});
        p = Parameters{};
        p.distortionModel = 1;
        cases.push_back({"brown_conrady", Algorithm::Distortion, p});
        p = Parameters{};
        p.scale = 0.6f;
        cases.push_back({"resize_down", Algorithm::Resize, p});
        p.bilinear = false;
        cases.push_back({"resize_nearest", Algorithm::Resize, p});
        for (int sort : {1, 2, 3}) {
            p = Parameters{};
            p.medianSort = sort;
            p.medianRadius = 2;
            cases.push_back({"median_network_" + std::to_string(sort), Algorithm::MedianFilter, p});
        }
        for (auto [width, height] : {std::pair{1, 1}, {3, 5}, {65, 67}, {257, 129}}) {
            Image image{width, height, ImagePixels(static_cast<std::size_t>(width) * height)};
            for (auto& pixel : image.pixels) pixel = static_cast<unsigned char>(random());
            if (reinterpret_cast<std::uintptr_t>(image.pixels.data()) % imagePageSize() != 0) {
                throw std::runtime_error("Image allocation is not page aligned");
            }
            for (auto test : cases) {
                test.parameters.seedX = width / 2;
                test.parameters.seedY = height / 2;
                if (image.pixels.size() < 3 && test.algorithm == Algorithm::MultiOtsu) continue;
                MetalProcessor copied(test.algorithm, image, test.parameters);
                MetalProcessor shared(test.algorithm, image, test.parameters, true);
                for (int repeat = 0; repeat < 3; ++repeat) {
                    const Image original = image;
                    Image expected;
                    copied.run(image, expected);
                    Image output;
                    shared.run(image, output);
                    if (metalDifference(expected, output).pixels != 0) throw std::runtime_error(test.name + " copy and zero-copy differ");
                    verify(test, image, output, shared);
                    if (image.pixels != original.pixels) throw std::runtime_error(test.name + " mutated its input");
                    Image inplace = image;
                    shared.run(inplace, inplace);
                    if (metalDifference(expected, inplace).pixels != 0) throw std::runtime_error(test.name + " in-place zero-copy differs");
                    for (auto& pixel : image.pixels) pixel = static_cast<unsigned char>(random());
                    if (repeat == 1) image.pixels.reserve(image.pixels.capacity() + imagePageSize());
                    checked += 2;
                }
                std::cout << width << 'x' << height << ' ' << test.name << " OK" << std::endl;
            }
        }
        for (auto [width, height] : {std::pair{131, 130}, {1025, 257}}) {
            Image image{width, height, ImagePixels(static_cast<std::size_t>(width) * height)};
            for (auto& pixel : image.pixels) pixel = static_cast<unsigned char>(random());
            for (auto [low, high] : {std::pair{0.0f, 0.0f}, {0.0f, 200.0f}, {50.0f, 100.0f}, {100.0f, 100.0f},
                                     {30.5f, 150.5f}, {2000.0f, 3000.0f}}) {
                Parameters values;
                values.cannyLow = low;
                values.cannyHigh = high;
                MetalCase test{"canny_components", Algorithm::Canny, values};
                MetalProcessor gpu(test.algorithm, image, values, true);
                Image output;
                for (int repeat = 0; repeat < 10; ++repeat) {
                    gpu.run(image, output);
                    verify(test, image, output, gpu);
                    ++checked;
                }
            }
        }
        Image flat{131, 130, ImagePixels(131 * 130, 100)};
        for (bool tiles : {false, true}) {
            Parameters values;
            values.localTiles = tiles;
            values.seedX = 0;
            values.seedY = 0;
            values.tolerance = 0;
            MetalCase test{"connected_region", Algorithm::RegionGrowing, values};
            MetalProcessor gpu(test.algorithm, flat, values, true);
            Image output;
            gpu.run(flat, output);
            verify(test, flat, output, gpu);
            ++checked;
        }
        std::cout << "Passed " << checked << " extension checks on " << metalDeviceName() << std::endl;
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << std::endl;
        return 1;
    }
}
