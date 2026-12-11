#include "algorithms.hpp"
#include "common_benchmarking.hpp"
#include "image_io.hpp"
#include "metal_cases.hpp"
#include "metal_utils.hpp"
#include <algorithm>
#include <iomanip>
#include <iostream>
#include <map>
#include <sstream>
#include <sys/utsname.h>

namespace {
struct ModeName {
    Mode mode;
    const char* name;
};

std::vector<int> parseSizes(const std::string& text) {
    std::vector<int> sizes;
    std::stringstream stream(text);
    std::string item;
    while (std::getline(stream, item, ',')) sizes.push_back(parseNumber<int>(item));
    if (sizes.empty()) throw std::invalid_argument("No image sizes");
    return sizes;
}

std::vector<std::string> parseNames(const std::string& text) {
    std::vector<std::string> names;
    std::stringstream stream(text);
    std::string item;
    while (std::getline(stream, item, ',')) {
        if (!item.empty()) names.push_back(item);
    }
    return names;
}

std::string imagePath(const std::string& pattern, int size) {
    const std::string marker = "{size}";
    const std::size_t position = pattern.find(marker);
    if (position == std::string::npos) throw std::invalid_argument("Image pattern needs {size}");
    return pattern.substr(0, position) + std::to_string(size) + pattern.substr(position + marker.size());
}
}

int main(int argc, char** argv) {
    try {
        BenchmarkOptions options(argc, argv, "images/cms_resolution_change/cms_256.png", "results/final_comparison.csv",
                                 {"--algorithm", "--sizes", "--rounds", "--budget", "--modes", "--images"});
        const std::vector<int> sizes = parseSizes(options.parameter("--sizes", "256,512,1024,2048,4096,8192"));
        const int fullRounds = parseNumber<int>(options.parameter("--rounds", "5"));
        const double budgetUs = parseNumber<double>(options.parameter("--budget", "500000"));
        const std::string selection = options.parameter("--algorithm", "all");
        const std::vector<std::string> selectedNames = parseNames(selection);
        const std::vector<std::string> selectedModes = parseNames(options.parameter("--modes", "all"));
        const std::string pattern = options.parameter("--images", "images/cms_resolution_change/cms_{size}.png");
        if (fullRounds <= 0 || budgetUs <= 0) throw std::invalid_argument("Rounds and budget must be positive");

        struct utsname system{};
        if (uname(&system) != 0) throw std::runtime_error("Could not read OS version");
        const std::string device = metalDeviceName();
        const std::string os = std::string(system.sysname) + " " + system.release + " " + system.machine;
        const std::vector<ModeName> allModes{{Mode::CPU1, "cpu_1t"}, {Mode::CPUN, "cpu_nt"}, {Mode::CPUNDynamic, "cpu_dynamic"},
                                             {Mode::GPU, "opencl"}, {Mode::GPUZeroCopy, "opencl_zero_copy"},
                                             {Mode::Metal, "metal"}, {Mode::MetalZeroCopy, "metal_zero_copy"}};
        std::size_t selected = 0;
        const bool basic = selection == "all";
        for (const auto& prototype : metalCases(!basic)) {
            if (!basic && std::find(selectedNames.begin(), selectedNames.end(), prototype.name) == selectedNames.end()) continue;
            ++selected;
            std::vector<ModeName> modes;
            for (const auto& entry : allModes) {
                if (entry.mode == Mode::GPUZeroCopy && !supportsZeroCopy(prototype.algorithm)) continue;
                if (selectedModes.front() != "all" &&
                    std::find(selectedModes.begin(), selectedModes.end(), entry.name) == selectedModes.end()) continue;
                modes.push_back(entry);
            }
            std::map<std::string, double> previousUs;
            for (const int size : sizes) {
                const std::string path = imagePath(pattern, size);
                const Image image = loadImage(path);
                Parameters base;
                base.seedX = image.width / 2;
                base.seedY = image.height / 2;
                MetalCase test = prototype;
                for (const auto& candidate : metalCases(!basic, base)) {
                    if (candidate.name == prototype.name) test = candidate;
                }
                const Image reference = metalCPUReference(test, image, options.threads);
                std::map<std::string, int> rounds;
                std::map<std::string, int> repeats;
                for (const auto& entry : modes) {
                    const auto found = previousUs.find(entry.name);
                    const double estimate = found == previousUs.end() ? 0.0 : found->second * 4.0;
                    if (estimate > 1000000.0) {
                        rounds[entry.name] = std::min(3, fullRounds);
                        repeats[entry.name] = 3;
                    } else if (estimate > 200000.0) {
                        rounds[entry.name] = std::min(3, fullRounds);
                        repeats[entry.name] = 5;
                    } else {
                        rounds[entry.name] = fullRounds;
                        repeats[entry.name] = estimate <= 0.0 ? 30 : std::clamp(static_cast<int>(budgetUs / estimate), 5, 30);
                    }
                }
                for (int round = 0; round < fullRounds; ++round) {
                    for (std::size_t offset = 0; offset < modes.size(); ++offset) {
                        const auto& entry = modes[(round + offset) % modes.size()];
                        if (round >= rounds[entry.name]) continue;
                        Image output;
                        const Timing timing = runAlgorithm(test.algorithm, entry.mode, image, test.parameters, options.threads,
                                                           repeats[entry.name], output);
                        const std::size_t different = metalDifference(reference, output).pixels;
                        previousUs[entry.name] = timing.totalUs;
                        std::ostringstream row;
                        row << std::setprecision(12) << std::quoted(path) << ',' << image.width << ',' << image.height << ','
                            << test.name << ',' << entry.name << ',' << round + 1 << ',' << offset + 1 << ','
                            << repeats[entry.name] << ',' << options.threads << ',' << timing.totalUs << ',' << timing.kernelUs << ','
                            << different << ',' << std::quoted(device) << ',' << std::quoted(os) << ','
                            << std::quoted(__clang_version__);
                        appendCsv(options.output,
                                  "image,width,height,algorithm,mode,round,order,repeats,threads,total_us,kernel_us,different_pixels,device,os,compiler",
                                  row.str());
                        std::cout << test.name << ' ' << size << ' ' << entry.name << " round " << round + 1 << ": "
                                  << timing.totalUs << " us, kernel " << timing.kernelUs << " us, different " << different << std::endl;
                    }
                }
            }
        }
        if (selected == 0 || (!basic && selected != selectedNames.size())) throw std::invalid_argument("Unknown algorithm in: " + selection);
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << std::endl;
        return 1;
    }
}
