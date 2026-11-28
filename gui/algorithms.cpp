#include "algorithms.hpp"
#ifdef __APPLE__
#include "metal_algorithms.hpp"
#endif
#include "bernsen.hpp"
#include "canny.hpp"
#include "common_benchmarking.hpp"
#include "contrast.hpp"
#include "convolution.hpp"
#include "distortion.hpp"
#include "gabor.hpp"
#include "median_filter.hpp"
#include "negative.hpp"
#include "otsu.hpp"
#include "parallel_utils.hpp"
#include "peaks_valleys_detection.hpp"
#include "region_growing.hpp"
#include "resize.hpp"
#include "thresholding.hpp"
#include <algorithm>
#include <array>
#include <cmath>
#include <stdexcept>
#include <utility>

namespace {
int medianStrip(const Parameters& parameters) {
    return static_cast<MedianSort>(parameters.medianSort) == MedianSort::Shared ? parameters.medianStrip : 1;
}

BrownConradyCoefficients brownConradyCoefficients(const Parameters& parameters) {
    return {parameters.k1, parameters.k2, parameters.k3, parameters.p1, parameters.p2};
}

GaborBank gaborBank(const Parameters& parameters) {
    return ::gaborBank(parameters.gaborSigma, parameters.gaborWavelength, parameters.gaborGamma, parameters.gaborOrientations);
}

template<class GPU>
Timing measureGPU(GPU& gpu, const Image& image, int repeats, Image& output) {
    Timing timing;
    std::vector<double> kernelTimes;
    cl_event kernelEvent = nullptr;
    timing.totalUs = measure([&] { gpu.run(image, output, &kernelEvent); }, repeats, [] {}, [&](int repeat) {
        double time = kernelTimeUs(kernelEvent);
        checkCL(clReleaseEvent(kernelEvent), "clReleaseEvent");
        if (repeat >= 0) kernelTimes.push_back(time);
    });
    timing.kernelUs = median(kernelTimes);
    return timing;
}

Timing runCPU(Algorithm algorithm, const Image& image, const Parameters& parameters, int threads, int repeats,
              Image& output) {
    output = image;
    switch (algorithm) {
        case Algorithm::Threshold:
            return {measure([&] { ThresholdParallel(output, parameters.threshold, threads); }, repeats,
                            [&] { output = image; }, [](int) {})};
        case Algorithm::Negative:
            return {measure([&] { negativeParallel(image, output, threads); }, repeats)};
        case Algorithm::Contrast:
            return {measure([&] { contrastParallel(image, output, threads, parameters.contrastFactor); }, repeats)};
        case Algorithm::Otsu:
            return {measure([&] { output = otsuSegmentation(image, threads); }, repeats)};
        case Algorithm::MultiOtsu: {
            Timing timing{measure([&] { output = multiOtsuSegmentation(image, parameters.classes, threads); }, repeats)};
            timing.thresholds = calculateMultiOtsuThresholds(calculateHistogram(image), parameters.classes);
            return timing;
        }
        case Algorithm::PeaksValleys: {
            Timing timing{measure([&] {
                peaks_valleys_detectionParallel(image, output, threads, parameters.maxClasses);
            }, repeats)};
            timing.thresholds = peaks_valleys_detectionThresholds(calculateHistogram(image), parameters.maxClasses,
                                                                  &timing.smoothingIterations);
            return timing;
        }
        case Algorithm::Bernsen:
            return {measure([&] {
                bernsenThreshold(image, output, parameters.radius, parameters.minContrast, threads);
            }, repeats)};
        case Algorithm::Niblack:
            return {measure([&] {
                niblackThreshold(image, output, parameters.radius, parameters.localThresholdK, threads);
            }, repeats)};
        case Algorithm::Sauvola:
            return {measure([&] {
                sauvolaThreshold(image, output, parameters.radius, parameters.localThresholdK, threads);
            }, repeats)};
        case Algorithm::Convolution: {
            const ConvolutionFilter& selected = convolutionFilters().at(parameters.filter);
            return {measure([&] {
                convolution(image, selected.kernel, selected.absoluteValue, output, threads);
            }, repeats)};
        }
        case Algorithm::MedianFilter: {
            const MedianSort sort = static_cast<MedianSort>(parameters.medianSort);
            if (sort == MedianSort::Standard) {
                return {measure([&] {
                    medianFilterParallel(image, output, threads, sort, parameters.medianRadius, 1, parameters.medianSwitching);
                }, repeats)};
            }
            const MedianNetwork network = buildMedianNetwork(sort, parameters.medianRadius, medianStrip(parameters));
            return {measure([&] {
                medianFilterParallel(image, output, threads, network, parameters.medianSwitching);
            }, repeats)};
        }
        case Algorithm::Distortion:
            if (parameters.distortionModel == 1) {
                BrownConradyCoefficients coefficients = brownConradyCoefficients(parameters);
                return {measure([&] { correctBrownConradyCPU(image, coefficients, output, threads); }, repeats)};
            }
            return {measure([&] {
                correctRadialDistortionCPU(image, parameters.k1, parameters.k2, output, threads);
            }, repeats)};
        case Algorithm::Resize: {
            int width = std::max(1, static_cast<int>(std::lround(image.width * parameters.scale)));
            int height = std::max(1, static_cast<int>(std::lround(image.height * parameters.scale)));
            if (parameters.bilinear) return {measure([&] { output = resizeBilinearCPU(image, width, height, threads); }, repeats)};
            return {measure([&] { output = resizeNearestCPU(image, width, height, threads); }, repeats)};
        }
        case Algorithm::RegionGrowing:
            if (threads == 1) {
                return {measure([&] {
                    output = regionGrowingCPU(image, parameters.seedX, parameters.seedY, parameters.tolerance);
                }, repeats)};
            }
            return {measure([&] {
                output = regionGrowingCPUParallel(image, parameters.seedX, parameters.seedY, parameters.tolerance, threads);
            }, repeats)};
        case Algorithm::Canny:
            return {measure([&] { canny(image, output, parameters.cannyLow, parameters.cannyHigh, threads); }, repeats)};
        case Algorithm::Gabor: {
            const GaborBank bank = gaborBank(parameters);
            return {measure([&] { gaborFilter(image, bank, output, threads); }, repeats)};
        }
    }
    throw std::logic_error("Unknown algorithm");
}

Timing runOtsuGPU(const Image& image, int repeats, Image& output) {
    OtsuGPU gpu(image);
    Timing timing;
    std::vector<double> kernelTimes;
    cl_event histogramEvent = nullptr;
    cl_event otsuThresholdEvent = nullptr;
    cl_event thresholdEvent = nullptr;
    timing.totalUs = measure([&] {
        gpu.run(image, output, &histogramEvent, &otsuThresholdEvent, &thresholdEvent);
    }, repeats, [] {}, [&](int repeat) {
        double time = kernelTimeUs(histogramEvent) + kernelTimeUs(otsuThresholdEvent) + kernelTimeUs(thresholdEvent);
        checkCL(clReleaseEvent(histogramEvent), "clReleaseEvent");
        checkCL(clReleaseEvent(otsuThresholdEvent), "clReleaseEvent");
        checkCL(clReleaseEvent(thresholdEvent), "clReleaseEvent");
        if (repeat >= 0) kernelTimes.push_back(time);
    });
    timing.kernelUs = median(kernelTimes);
    return timing;
}

Timing runMultiOtsuGPU(const Image& image, const Parameters& parameters, bool zeroCopy, int repeats, Image& output) {
    MultiOtsuGPU gpu(image, parameters.classes, zeroCopy);
    Timing timing;
    std::vector<double> kernelTimes;
    cl_event histogramEvent = nullptr;
    std::vector<cl_event> thresholdsEvents;
    cl_event lookupEvent = nullptr;
    timing.totalUs = measure([&] {
        gpu.run(image, output, &histogramEvent, &thresholdsEvents, &lookupEvent);
    }, repeats, [] {}, [&](int repeat) {
        double time = kernelTimeUs(histogramEvent) + kernelTimeUs(lookupEvent);
        checkCL(clReleaseEvent(histogramEvent), "clReleaseEvent");
        checkCL(clReleaseEvent(lookupEvent), "clReleaseEvent");
        for (cl_event event : thresholdsEvents) {
            time += kernelTimeUs(event);
            checkCL(clReleaseEvent(event), "clReleaseEvent");
        }
        thresholdsEvents.clear();
        if (repeat >= 0) kernelTimes.push_back(time);
    });
    timing.kernelUs = median(kernelTimes);
    timing.thresholds = gpu.thresholds();
    return timing;
}

Timing runBernsenGPU(const Image& image, const Parameters& parameters, int repeats, Image& output) {
    BernsenGPU gpu(image, parameters.radius, parameters.minContrast);
    Timing timing;
    std::vector<double> kernelTimes;
    cl_event rowEvent = nullptr;
    cl_event columnEvent = nullptr;
    timing.totalUs = measure([&] { gpu.run(image, output, &rowEvent, &columnEvent); }, repeats, [] {}, [&](int repeat) {
        double time = kernelTimeUs(rowEvent) + kernelTimeUs(columnEvent);
        checkCL(clReleaseEvent(rowEvent), "clReleaseEvent");
        checkCL(clReleaseEvent(columnEvent), "clReleaseEvent");
        if (repeat >= 0) kernelTimes.push_back(time);
    });
    timing.kernelUs = median(kernelTimes);
    return timing;
}

Timing runPeaksValleysGPU(const Image& image, const Parameters& parameters, bool zeroCopy, int repeats, Image& output) {
    Peaks_valleys_detectionGPU gpu(image, parameters.maxClasses, zeroCopy);
    Timing timing;
    std::vector<double> kernelTimes;
    cl_event histogramEvent = nullptr;
    cl_event thresholdsEvent = nullptr;
    cl_event lookupEvent = nullptr;
    timing.totalUs = measure([&] {
        gpu.run(image, output, &histogramEvent, &thresholdsEvent, &lookupEvent);
    }, repeats, [] {}, [&](int repeat) {
        double time = kernelTimeUs(histogramEvent) + kernelTimeUs(thresholdsEvent) + kernelTimeUs(lookupEvent);
        checkCL(clReleaseEvent(histogramEvent), "clReleaseEvent");
        checkCL(clReleaseEvent(thresholdsEvent), "clReleaseEvent");
        checkCL(clReleaseEvent(lookupEvent), "clReleaseEvent");
        if (repeat >= 0) kernelTimes.push_back(time);
    });
    timing.kernelUs = median(kernelTimes);
    timing.thresholds = gpu.thresholds();
    timing.smoothingIterations = gpu.iterations();
    return timing;
}

Timing runRegionGrowingGPU(const Image& image, const Parameters& parameters, int repeats, Image& output) {
    RegionGrowingGPU gpu(image, parameters.seedX, parameters.seedY, parameters.tolerance, parameters.localTiles);
    Timing timing;
    std::vector<double> kernelTimes;
    double kernelUs = 0.0;
    timing.totalUs = measure([&] { gpu.run(image, output, &kernelUs); }, repeats, [] {}, [&](int repeat) {
        if (repeat >= 0) kernelTimes.push_back(kernelUs);
    });
    timing.kernelUs = median(kernelTimes);
    return timing;
}

Timing runCannyGPU(const Image& image, const Parameters& parameters, int repeats, Image& output) {
    CannyGPU gpu(image, parameters.cannyLow, parameters.cannyHigh);
    Timing timing;
    std::vector<double> kernelTimes;
    double kernelUs = 0.0;
    timing.totalUs = measure([&] { gpu.run(image, output, &kernelUs); }, repeats, [] {}, [&](int repeat) {
        if (repeat >= 0) kernelTimes.push_back(kernelUs);
    });
    timing.kernelUs = median(kernelTimes);
    return timing;
}

Timing runGPU(Algorithm algorithm, const Image& image, const Parameters& parameters, bool zeroCopy, int repeats,
              Image& output) {
    output = image;
    switch (algorithm) {
        case Algorithm::Threshold: {
            ThresholdGPU gpu(image, parameters.threshold);
            return measureGPU(gpu, image, repeats, output);
        }
        case Algorithm::Negative: {
            NegativeGPU gpu(image);
            return measureGPU(gpu, image, repeats, output);
        }
        case Algorithm::Contrast: {
            ContrastGPU gpu(image, parameters.contrastFactor);
            return measureGPU(gpu, image, repeats, output);
        }
        case Algorithm::Otsu:
            return runOtsuGPU(image, repeats, output);
        case Algorithm::MultiOtsu:
            return runMultiOtsuGPU(image, parameters, zeroCopy, repeats, output);
        case Algorithm::PeaksValleys:
            return runPeaksValleysGPU(image, parameters, zeroCopy, repeats, output);
        case Algorithm::Bernsen:
            return runBernsenGPU(image, parameters, repeats, output);
        case Algorithm::Niblack: {
            LocalThresholdGPU gpu(image, LocalThresholdMethod::Niblack, parameters.radius, parameters.localThresholdK);
            return measureGPU(gpu, image, repeats, output);
        }
        case Algorithm::Sauvola: {
            LocalThresholdGPU gpu(image, LocalThresholdMethod::Sauvola, parameters.radius, parameters.localThresholdK);
            return measureGPU(gpu, image, repeats, output);
        }
        case Algorithm::Convolution: {
            const ConvolutionFilter& selected = convolutionFilters().at(parameters.filter);
            ConvolutionGPU gpu(image, selected.kernel, selected.absoluteValue, parameters.convolutionLocalTile);
            return measureGPU(gpu, image, repeats, output);
        }
        case Algorithm::MedianFilter: {
            MedianFilterGPU gpu(image, static_cast<MedianSort>(parameters.medianSort), parameters.medianRadius,
                                medianStrip(parameters), parameters.medianSwitching);
            return measureGPU(gpu, image, repeats, output);
        }
        case Algorithm::Distortion: {
            if (parameters.distortionModel == 1) {
                BrownConradyGPU gpu(image, brownConradyCoefficients(parameters));
                return measureGPU(gpu, image, repeats, output);
            }
            RadialDistortionGPU gpu(image, parameters.k1, parameters.k2);
            return measureGPU(gpu, image, repeats, output);
        }
        case Algorithm::Resize: {
            int width = std::max(1, static_cast<int>(std::lround(image.width * parameters.scale)));
            int height = std::max(1, static_cast<int>(std::lround(image.height * parameters.scale)));
            output.width = width;
            output.height = height;
            output.pixels.resize(static_cast<std::size_t>(width) * height);
            ResizeGPU gpu(image, width, height, parameters.bilinear);
            return measureGPU(gpu, image, repeats, output);
        }
        case Algorithm::RegionGrowing:
            return runRegionGrowingGPU(image, parameters, repeats, output);
        case Algorithm::Canny:
            return runCannyGPU(image, parameters, repeats, output);
        case Algorithm::Gabor: {
            GaborGPU gpu(image, gaborBank(parameters));
            return measureGPU(gpu, image, repeats, output);
        }
    }
    throw std::logic_error("Unknown algorithm");
}
}

const std::vector<std::string>& convolutionFilterNames() {
    static const std::vector<std::string> names = [] {
        std::vector<std::string> result;
        for (const auto& filter : convolutionFilters()) result.push_back(filter.name);
        return result;
    }();
    return names;
}

bool supportsZeroCopy(Algorithm algorithm) {
    return algorithm == Algorithm::MultiOtsu || algorithm == Algorithm::PeaksValleys;
}

Timing runAlgorithm(Algorithm algorithm, Mode mode, const Image& image, const Parameters& parameters,
                    int threads, int repeats, Image& output) {
    if (mode == Mode::GPUZeroCopy && !supportsZeroCopy(algorithm)) {
        throw std::invalid_argument("This algorithm has no zero-copy GPU version");
    }
    if (mode == Mode::GPU || mode == Mode::GPUZeroCopy) {
        Timing timing = runGPU(algorithm, image, parameters, mode == Mode::GPUZeroCopy, repeats, output);
        timing.gpuTimingMethod = "opencl_event_sum";
        return timing;
    }
    if (mode == Mode::Metal || mode == Mode::MetalZeroCopy) {
#ifdef __APPLE__
        MetalProcessor gpu(algorithm, image, parameters, mode == Mode::MetalZeroCopy);
        Timing timing;
        std::vector<double> kernelTimes;
        timing.totalUs = measure([&] { gpu.run(image, output); }, repeats, [] {}, [&](int repeat) {
            if (repeat >= 0) kernelTimes.push_back(gpu.kernelTimeUs());
        });
        timing.kernelUs = median(kernelTimes);
        if (!gpu.thresholds().empty()) timing.thresholds = gpu.thresholds();
        if (algorithm == Algorithm::PeaksValleys) timing.smoothingIterations = gpu.iterations();
        timing.gpuTimingMethod = gpu.profilingMethod();
        return timing;
#else
        throw std::runtime_error("Metal is available on macOS");
#endif
    }
    if (mode == Mode::CPUNDynamic) {
        ScopedParallelSettings dynamic({Schedule::Dynamic, 8, nullptr});
        return runCPU(algorithm, image, parameters, threads, repeats, output);
    }
    return runCPU(algorithm, image, parameters, mode == Mode::CPU1 ? 1 : threads, repeats, output);
}
