#include "algorithms.hpp"
#include "common_benchmarking.hpp"
#include "image_io.hpp"
#include "metal_cases.hpp"
#include <algorithm>
#include <chrono>
#include <iomanip>
#include <iostream>
#include <map>
#include <sstream>
#include <thread>

namespace {
std::vector<std::string> split(const std::string& text, char separator) {
    std::vector<std::string> parts;
    std::stringstream stream(text);
    std::string item;
    while (std::getline(stream, item, separator)) {
        if (!item.empty()) parts.push_back(item);
    }
    return parts;
}

long long epochMs() {
    return std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::system_clock::now().time_since_epoch()).count();
}
}

int main(int argc, char** argv) {
    try {
        BenchmarkOptions options(argc, argv, "images/cms_resolution_change/cms_2048.png", "results/energy/windows.csv",
                                 {"--cases", "--seconds", "--gap"});
        const double seconds = parseNumber<double>(options.parameter("--seconds", "6"));
        const double gap = parseNumber<double>(options.parameter("--gap", "3"));
        const std::map<std::string, Mode> modes{{"cpu_1t", Mode::CPU1}, {"cpu_nt", Mode::CPUN}, {"cpu_dynamic", Mode::CPUNDynamic},
                                                {"opencl", Mode::GPU}, {"metal", Mode::Metal}, {"metal_zero_copy", Mode::MetalZeroCopy}};
        for (const std::string& item : split(options.parameter("--cases", ""), ';')) {
            const std::vector<std::string> fields = split(item, ':');
            if (fields.size() != 3) throw std::invalid_argument("Case must be algorithm:mode:size, got " + item);
            const std::string path = "images/cms_resolution_change/cms_" + fields[2] + ".png";
            const Image image = loadImage(path);
            Parameters base;
            base.seedX = image.width / 2;
            base.seedY = image.height / 2;
            const auto cases = metalCases(true, base);
            const auto found = std::find_if(cases.begin(), cases.end(), [&](const MetalCase& test) { return test.name == fields[0]; });
            if (found == cases.end()) throw std::invalid_argument("Unknown algorithm " + fields[0]);
            const auto mode = modes.find(fields[1]);
            if (mode == modes.end()) throw std::invalid_argument("Unknown mode " + fields[1]);
            Image output;
            const double estimate = runAlgorithm(found->algorithm, mode->second, image, found->parameters, options.threads, 3, output).totalUs;
            const int repeats = std::max(5, static_cast<int>(seconds * 1e6 / std::max(estimate, 1.0)));
            std::this_thread::sleep_for(std::chrono::duration<double>(gap));
            const long long start = epochMs();
            const Timing timing = runAlgorithm(found->algorithm, mode->second, image, found->parameters, options.threads, repeats, output);
            const long long end = epochMs();
            std::ostringstream row;
            row << std::setprecision(12) << fields[0] << ',' << fields[1] << ',' << image.width << ',' << options.threads << ','
                << repeats << ',' << start << ',' << end << ',' << timing.totalUs << ',' << timing.kernelUs;
            appendCsv(options.output, "algorithm,mode,width,threads,repeats,start_ms,end_ms,median_us,kernel_us", row.str());
            std::cout << item << ": " << repeats << " runs, " << (end - start) / 1000.0 << " s, median " << timing.totalUs << " us" << std::endl;
        }
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << std::endl;
        return 1;
    }
}
