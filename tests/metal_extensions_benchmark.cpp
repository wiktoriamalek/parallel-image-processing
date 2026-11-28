#include "algorithms.hpp"
#include "common_benchmarking.hpp"
#include "image_io.hpp"
#include "metal_algorithms.hpp"
#include "metal_cases.hpp"
#include "metal_utils.hpp"
#include <iomanip>
#include <iostream>
#include <numeric>
#include <sys/utsname.h>

int main(int argc, char** argv) {
    try {
        BenchmarkOptions options(argc, argv, "images/cms_resolution_change/cms_2048.png", "results/metal_extensions.csv",
                                 {"--algorithm", "--rounds", "--low", "--high", "--cpu"});
        const int rounds = parseNumber<int>(options.parameter("--rounds", "5"));
        if (rounds <= 0) throw std::invalid_argument("Rounds must be positive");
        const Image image = loadImage(options.image);
        Parameters base;
        base.seedX = image.width / 2;
        base.seedY = image.height / 2;
        base.cannyLow = parseNumber<float>(options.parameter("--low", "50"));
        base.cannyHigh = parseNumber<float>(options.parameter("--high", "100"));
        const std::string selection = options.parameter("--algorithm", "all");
        const bool measureCPU = parseNumber<int>(options.parameter("--cpu", "1")) != 0;
        const auto cases = metalCases(false, base);
        bool selected = false;
        struct utsname system{};
        if (uname(&system) != 0) throw std::runtime_error("Could not read OS version");
        const std::string device = metalDeviceName();
        const std::string os = std::string(system.sysname) + " " + system.release + " " + system.machine;
        for (const auto& test : cases) {
            if (selection != "all" && selection != test.name) continue;
            selected = true;
            const Image reference = metalCPUReference(test, image);
            if (measureCPU) {
                for (auto [mode, name] : {std::pair{Mode::CPU1, "cpu_1t"}, {Mode::CPUN, "cpu_nt"}, {Mode::CPUNDynamic, "cpu_dynamic"}}) {
                    Image output;
                    const auto timing = runAlgorithm(test.algorithm, mode, image, test.parameters, options.threads, options.repeats, output);
                    std::ostringstream row;
                    row << std::setprecision(12) << std::quoted(options.image) << ',' << image.width << ',' << image.height << ','
                        << test.name << ',' << base.cannyLow << ',' << base.cannyHigh << ',' << name << ',' << options.threads << ','
                        << options.repeats << ',' << timing.totalUs << ',' << metalDifference(reference, output).pixels;
                    appendCsv(options.output + ".cpu.csv", "image,width,height,algorithm,low,high,mode,threads,repeats,total_us,cpu_different_pixels", row.str());
                    std::cout << test.name << ' ' << name << ' ' << timing.totalUs << " us" << std::endl;
                }
            }
            std::vector<std::pair<bool, bool>> variants{{false, true}, {true, true}};
            if (test.algorithm == Algorithm::Canny) variants = {{false, false}, {true, false}, {false, true}, {true, true}};
            for (int round = 0; round < rounds; ++round) {
                const std::size_t start = round % variants.size();
                for (std::size_t offset = 0; offset < variants.size(); ++offset) {
                    const std::size_t variantIndex = (start + offset) % variants.size();
                    const auto [zeroCopy, components] = variants[variantIndex];
                    Parameters p = test.parameters;
                    p.cannyComponents = components;
                    MetalProcessor gpu(test.algorithm, image, p, zeroCopy);
                    Image output;
                    std::vector<double> totalTimes;
                    std::vector<double> kernelTimes;
                    std::vector<int> iterations;
                    const auto warmUpEnd = std::chrono::steady_clock::now() + std::chrono::milliseconds(200);
                    for (int warmUp = 0; warmUp < 5 || std::chrono::steady_clock::now() < warmUpEnd; ++warmUp) {
                        gpu.run(image, output);
                        gpu.kernelTimeUs();
                    }
                    for (int repeat = 0; repeat < options.repeats; ++repeat) {
                        const auto begin = std::chrono::steady_clock::now();
                        gpu.run(image, output);
                        const auto end = std::chrono::steady_clock::now();
                        totalTimes.push_back(std::chrono::duration<double, std::micro>(end - begin).count());
                        kernelTimes.push_back(gpu.kernelTimeUs());
                        iterations.push_back(gpu.iterations());
                    }
                    const auto difference = metalDifference(reference, output);
                    if (test.algorithm == Algorithm::Otsu || test.algorithm == Algorithm::MultiOtsu) {
                        checkMetalSegmentation(test, image, output, gpu.thresholds());
                    } else if (difference.pixels != 0) {
                        throw std::runtime_error(test.name + " differs from CPU on " + std::to_string(difference.pixels) + " pixels");
                    }
                    for (int repeat = 0; repeat < options.repeats; ++repeat) {
                        std::ostringstream row;
                        row << std::setprecision(12) << std::quoted(options.image) << ',' << image.width << ',' << image.height << ','
                            << test.name << ',' << base.cannyLow << ',' << base.cannyHigh << ',' << round + 1 << ',' << offset + 1 << ','
                            << zeroCopy << ',' << (test.algorithm == Algorithm::Canny ? components ? "components" : "tiles" : "none") << ','
                            << repeat + 1 << ',' << totalTimes[repeat] << ',' << kernelTimes[repeat] << ',' << iterations[repeat] << ','
                            << difference.pixels << ',' << std::count(output.pixels.begin(), output.pixels.end(), 255) << ','
                            << std::quoted(device) << ',' << std::quoted(os) << ',' << std::quoted(IMAGE_BUILD_TYPE) << ','
                            << std::quoted(__clang_version__);
                        appendCsv(options.output,
                                  "image,width,height,algorithm,low,high,round,order,zero_copy,hysteresis,repeat,total_us,kernel_us,iterations,cpu_different_pixels,white_pixels,device,os,build_type,compiler",
                                  row.str());
                    }
                    std::cout << test.name << " round " << round + 1 << ' ' << (zeroCopy ? "zero-copy" : "copy") << ' '
                              << (test.algorithm == Algorithm::Canny ? components ? "components" : "tiles" : "") << ' '
                              << median(totalTimes) << " us, kernel " << median(kernelTimes) << " us" << std::endl;
                }
            }
        }
        if (!selected) throw std::invalid_argument("Unknown algorithm: " + selection);
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << std::endl;
        return 1;
    }
}
