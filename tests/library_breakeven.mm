#include "common_benchmarking.hpp"
#include "image_io.hpp"

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#import <MetalPerformanceShaders/MetalPerformanceShaders.h>

#include <algorithm>
#include <chrono>
#include <cstring>
#include <functional>
#include <iomanip>
#include <iostream>
#include <map>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
using Factory = std::function<MPSUnaryImageKernel*(id<MTLDevice>)>;

std::vector<std::string> split(const std::string& text) {
    std::vector<std::string> parts;
    std::stringstream stream(text);
    std::string item;
    while (std::getline(stream, item, ',')) {
        if (!item.empty()) parts.push_back(item);
    }
    return parts;
}

std::map<std::string, Factory> kernels() {
    std::map<std::string, Factory> list;
    list["threshold"] = [](id<MTLDevice> device) {
        static const float transform[3] = {1.0f, 0.0f, 0.0f};
        return (MPSUnaryImageKernel*)[[MPSImageThresholdBinary alloc] initWithDevice:device
                                                                      thresholdValue:127.5f / 255.0f
                                                                        maximumValue:1.0f
                                                            linearGrayColorTransform:transform];
    };
    list["sharpen"] = [](id<MTLDevice> device) {
        static const float weights[9] = {0, -1, 0, -1, 5, -1, 0, -1, 0};
        return (MPSUnaryImageKernel*)[[MPSImageConvolution alloc] initWithDevice:device kernelWidth:3 kernelHeight:3 weights:weights];
    };
    list["box_3"] = [](id<MTLDevice> device) {
        return (MPSUnaryImageKernel*)[[MPSImageBox alloc] initWithDevice:device kernelWidth:3 kernelHeight:3];
    };
    for (int diameter : {3, 5, 7}) {
        list["median_" + std::to_string(diameter)] = [diameter](id<MTLDevice> device) {
            return (MPSUnaryImageKernel*)[[MPSImageMedian alloc] initWithDevice:device kernelDiameter:diameter];
        };
    }
    list["gaussian_s2"] = [](id<MTLDevice> device) {
        return (MPSUnaryImageKernel*)[[MPSImageGaussianBlur alloc] initWithDevice:device sigma:2.0f];
    };
    list["dilate_3"] = [](id<MTLDevice> device) {
        return (MPSUnaryImageKernel*)[[MPSImageAreaMax alloc] initWithDevice:device kernelWidth:3 kernelHeight:3];
    };
    list["erode_3"] = [](id<MTLDevice> device) {
        return (MPSUnaryImageKernel*)[[MPSImageAreaMin alloc] initWithDevice:device kernelWidth:3 kernelHeight:3];
    };
    list["dilate_9"] = [](id<MTLDevice> device) {
        return (MPSUnaryImageKernel*)[[MPSImageAreaMax alloc] initWithDevice:device kernelWidth:9 kernelHeight:9];
    };
    list["laplacian"] = [](id<MTLDevice> device) {
        return (MPSUnaryImageKernel*)[[MPSImageLaplacian alloc] initWithDevice:device];
    };
    list["resize_bilinear"] = [](id<MTLDevice> device) {
        return (MPSUnaryImageKernel*)[[MPSImageBilinearScale alloc] initWithDevice:device];
    };
    return list;
}

struct Runner {
    id<MTLCommandQueue> queue;
    MPSUnaryImageKernel* kernel;
    id<MTLBuffer> inputBuffer;
    id<MTLBuffer> outputBuffer;
    id<MTLTexture> input;
    id<MTLTexture> output;
    int width, height, outputWidth, outputHeight;

    Runner(id<MTLDevice> device, id<MTLCommandQueue> commandQueue, MPSUnaryImageKernel* imageKernel, int w, int h, int scale)
        : queue(commandQueue), kernel(imageKernel), width(w), height(h), outputWidth(w * scale), outputHeight(h * scale) {
        kernel.edgeMode = MPSImageEdgeModeClamp;
        inputBuffer = [device newBufferWithLength:static_cast<std::size_t>(width) * height options:MTLResourceStorageModeShared];
        outputBuffer = [device newBufferWithLength:static_cast<std::size_t>(outputWidth) * outputHeight options:MTLResourceStorageModeShared];
        input = [inputBuffer newTextureWithDescriptor:descriptor(width, height) offset:0 bytesPerRow:width];
        output = [outputBuffer newTextureWithDescriptor:descriptor(outputWidth, outputHeight) offset:0 bytesPerRow:outputWidth];
        if (!input || !output) throw std::runtime_error("Could not create linear textures");
    }

    static MTLTextureDescriptor* descriptor(int w, int h) {
        MTLTextureDescriptor* result = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatR8Unorm width:w height:h mipmapped:NO];
        result.usage = MTLTextureUsageShaderRead | MTLTextureUsageShaderWrite;
        result.storageMode = MTLStorageModeShared;
        return result;
    }

    double run(const Image& image, Image& result) {
        @autoreleasepool {
            std::memcpy([inputBuffer contents], image.pixels.data(), image.pixels.size());
            id<MTLCommandBuffer> commandBuffer = [queue commandBuffer];
            [kernel encodeToCommandBuffer:commandBuffer sourceTexture:input destinationTexture:output];
            [commandBuffer commit];
            [commandBuffer waitUntilCompleted];
            if ([commandBuffer status] != MTLCommandBufferStatusCompleted) throw std::runtime_error("MPS command buffer failed");
            result.width = outputWidth;
            result.height = outputHeight;
            result.pixels.resize(static_cast<std::size_t>(outputWidth) * outputHeight);
            std::memcpy(result.pixels.data(), [outputBuffer contents], result.pixels.size());
            return ([commandBuffer GPUEndTime] - [commandBuffer GPUStartTime]) * 1e6;
        }
    }
};
}

int main(int argc, char* argv[]) {
    try {
        @autoreleasepool {
            BenchmarkOptions options(argc, argv, "images/cms_resolution_change/cms_2048.png", "results/library_validation/mps.csv",
                                     {"--sizes", "--algorithms", "--round", "--save-outputs"});
            const auto all = kernels();
            std::vector<std::string> names;
            for (const auto& [name, factory] : all) names.push_back(name);
            if (options.parameter("--algorithms", "all") != "all") names = split(options.parameter("--algorithms", ""));
            const int round = parseNumber<int>(options.parameter("--round", "1"));
            std::rotate(names.begin(), names.begin() + (round - 1) % names.size(), names.end());
            const std::string saveDirectory = options.parameter("--save-outputs", "");
            id<MTLDevice> device = MTLCreateSystemDefaultDevice();
            if (!device || !MPSSupportsMTLDevice(device)) throw std::runtime_error("No Metal GPU supported by MPS");
            id<MTLCommandQueue> queue = [device newCommandQueue];
            for (const std::string& size : split(options.parameter("--sizes", "256,512,1024,2048,4096,8192"))) {
                const std::string path = "images/cms_resolution_change/cms_" + size + ".png";
                const Image image = loadImage(path);
                for (const std::string& name : names) {
                    const auto found = all.find(name);
                    if (found == all.end()) throw std::invalid_argument("Unknown algorithm " + name);
                    Runner runner(device, queue, found->second(device), image.width, image.height, name == "resize_bilinear" ? 2 : 1);
                    Image output;
                    for (int warmUp = 0; warmUp < 5; ++warmUp) runner.run(image, output);
                    std::vector<double> totals, kernelTimes;
                    for (int repeat = 0; repeat < options.repeats; ++repeat) {
                        const auto start = std::chrono::steady_clock::now();
                        kernelTimes.push_back(runner.run(image, output));
                        totals.push_back(std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - start).count());
                    }
                    if (!saveDirectory.empty()) saveImage(saveDirectory + "/" + name + "_" + size + ".png", output);
                    std::ostringstream row;
                    row << std::fixed << std::setprecision(3) << '"' << path << '"' << ',' << image.width << ',' << image.height << ',' << name
                        << ",metal," << round << ',' << options.repeats << ',' << median(totals) << ',' << median(kernelTimes) << ','
                        << [[device name] UTF8String];
                    appendCsv(options.output, "image,width,height,algorithm,mode,round,repeats,total_us,kernel_us,device", row.str());
                    std::cout << std::left << std::setw(18) << name << std::right << std::setw(6) << image.width << std::fixed << std::setprecision(1)
                              << std::setw(12) << median(totals) << " us" << std::setw(12) << median(kernelTimes) << " us" << std::endl;
                }
            }
        }
    } catch (const std::exception& error) {
        std::cerr << error.what() << std::endl;
        return 1;
    }
    return 0;
}
