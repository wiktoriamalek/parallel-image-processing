#include "algorithms.hpp"
#include "common_benchmarking.hpp"
#include "image_io.hpp"
#include "metal_cases.hpp"
#include <algorithm>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <sys/utsname.h>

namespace {
struct Entry {
    Mode mode;
    const char* name;
    int threads;
};

std::vector<int> parseList(const std::string& text) {
    std::vector<int> values;
    std::stringstream stream(text);
    std::string item;
    while (std::getline(stream, item, ',')) values.push_back(parseNumber<int>(item));
    if (values.empty()) throw std::invalid_argument("Empty list");
    for (const int value : values) {
        if (value <= 0) throw std::invalid_argument("Thread counts must be positive");
    }
    return values;
}

int repeatsFor(double estimateUs, double budgetUs) {
    if (estimateUs > 1000000.0) return 3;
    if (estimateUs > 200000.0) return 5;
    return std::clamp(static_cast<int>(budgetUs / std::max(estimateUs, 1.0)), 5, 30);
}
}

int main(int argc, char** argv) {
    try {
        BenchmarkOptions options(argc, argv, "images/cms_resolution_change/cms_2048.png", "results/thread_scaling_final.csv",
                                 {"--algorithm", "--size", "--thread-list", "--rounds", "--budget", "--overhead"});
        const int size = parseNumber<int>(options.parameter("--size", "2048"));
        const std::vector<int> threadList = parseList(options.parameter("--thread-list", "1,2,3,4,5,6,7,8,9,10,11,12,14,16,22"));
        const int fullRounds = parseNumber<int>(options.parameter("--rounds", "5"));
        const double budgetUs = parseNumber<double>(options.parameter("--budget", "500000"));
        const std::string selection = options.parameter("--algorithm", "all");
        const bool overhead = options.parameter("--overhead", "no") == "yes";
        if (fullRounds <= 0 || budgetUs <= 0) throw std::invalid_argument("Rounds and budget must be positive");

        struct utsname system{};
        if (uname(&system) != 0) throw std::runtime_error("Could not read OS version");
        const std::string os = std::string(system.sysname) + " " + system.release + " " + system.machine;
        const std::string path = "images/cms_resolution_change/cms_" + std::to_string(size) + ".png";
        const std::string header = "image,width,height,algorithm,mode,threads,round,order,repeats,total_us,different_pixels,os,compiler";
        auto write = [&](int width, int height, const std::string& algorithm, const std::string& mode, int threads, int round, int order,
                         int repeats, double totalUs, std::size_t different) {
            std::ostringstream row;
            row << std::setprecision(12) << std::quoted(path) << ',' << width << ',' << height << ',' << algorithm << ',' << mode << ','
                << threads << ',' << round << ',' << order << ',' << repeats << ',' << totalUs << ',' << different << ','
                << std::quoted(os) << ',' << std::quoted(__clang_version__);
            appendCsv(options.output, header, row.str());
            std::cout << algorithm << ' ' << mode << ' ' << threads << " threads, round " << round << ": " << totalUs << " us, different "
                      << different << std::endl;
        };

        const Image image = loadImage(path);
        if (overhead) {
            for (int round = 0; round < fullRounds; ++round) {
                for (std::size_t offset = 0; offset < threadList.size(); ++offset) {
                    const std::size_t start = static_cast<std::size_t>(round) * threadList.size() / fullRounds;
                    const int threads = threadList[(start + offset) % threadList.size()];
                    write(image.width, image.height, "empty_threads", "overhead", threads, round + 1, static_cast<int>(offset + 1), 30,
                          measureThreadOverhead(threads, 30), 0);
                }
            }
        }
        if (selection == "none") return 0;

        Parameters base;
        base.seedX = image.width / 2;
        base.seedY = image.height / 2;
        bool selected = false;
        for (const auto& test : metalCases(false, base)) {
            if (selection != "all" && selection != test.name) continue;
            selected = true;
            const Image reference = metalCPUReference(test, image, 11);
            std::vector<Entry> entries{{Mode::CPU1, "cpu_1t", 1}};
            for (const int threads : threadList) {
                entries.push_back({Mode::CPUN, "cpu_nt", threads});
                entries.push_back({Mode::CPUNDynamic, "cpu_dynamic", threads});
            }
            Image probe;
            const double singleUs = runAlgorithm(test.algorithm, Mode::CPU1, image, test.parameters, 1, 3, probe).totalUs;
            const int rounds = singleUs > 200000.0 ? std::min(3, fullRounds) : fullRounds;
            std::vector<int> repeats;
            for (const auto& entry : entries) {
                const double estimate = singleUs / std::min(entry.threads, 8);
                repeats.push_back(repeatsFor(estimate, budgetUs));
            }
            for (int round = 0; round < rounds; ++round) {
                const std::size_t start = static_cast<std::size_t>(round) * entries.size() / rounds;
                for (std::size_t offset = 0; offset < entries.size(); ++offset) {
                    const std::size_t index = (start + offset) % entries.size();
                    const Entry& entry = entries[index];
                    Image output;
                    const Timing timing = runAlgorithm(test.algorithm, entry.mode, image, test.parameters, entry.threads, repeats[index], output);
                    write(image.width, image.height, test.name, entry.name, entry.threads, round + 1, static_cast<int>(offset + 1),
                          repeats[index], timing.totalUs, metalDifference(reference, output).pixels);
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
