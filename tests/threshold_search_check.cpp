#include "image_io.hpp"
#include "otsu.hpp"
#include "peaks_valleys_detection.hpp"
#include "opencl_utils.hpp"
#include <algorithm>
#include <chrono>
#include <iostream>
#include <vector>

template <class F> double medianUs(F f, int repeats) {
    for (int i = 0; i < 50; ++i) f();
    std::vector<double> t;
    for (int i = 0; i < repeats; ++i) {
        auto a = std::chrono::steady_clock::now();
        f();
        t.push_back(std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - a).count());
    }
    std::sort(t.begin(), t.end());
    return t[t.size() / 2];
}

int main() {
    for (int size : {256, 512, 1024, 2048, 4096, 8192}) {
        const Image image = loadImage("images/cms_resolution_change/cms_" + std::to_string(size) + ".png");
        const Histogram h = calculateHistogram(image);
        int steps = 0;
        const auto raw = peaks_valleys_detectionThresholds(h, 256, nullptr);
        const auto three = peaks_valleys_detectionThresholds(h, 3, &steps);
        volatile std::size_t sink = 0;
        const double valleysUs = medianUs([&] { sink = peaks_valleys_detectionThresholds(h, 3, nullptr).size(); }, 2001);
        const double otsuUs = medianUs([&] { sink = calculateMultiOtsuThresholds(h, 3).size(); }, 2001);
        std::vector<double> gpu;
        for (bool zeroCopy : {false, true}) {
            Peaks_valleys_detectionGPU detector(image, 3, zeroCopy);
            Image output = image;
            std::vector<double> times;
            for (int r = 0; r < 60; ++r) {
                cl_event event;
                detector.run(image, output, nullptr, &event, nullptr);
                if (r >= 10) times.push_back(kernelTimeUs(event));
                clReleaseEvent(event);
            }
            std::sort(times.begin(), times.end());
            gpu.push_back(times[times.size() / 2]);
            if (detector.iterations() != steps) std::cout << "GPU iterations differ: " << detector.iterations() << std::endl;
        }
        std::cout << size << ": raw peaks " << raw.size() + 1 << ", smoothing steps " << steps << ", thresholds " << three.size()
                  << ", CPU valleys " << valleysUs << " us, CPU multi-Otsu " << otsuUs << " us, GPU valleys kernel " << gpu[0] << " / " << gpu[1] << " us" << std::endl;
    }
    return 0;
}
