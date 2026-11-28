#include "image.hpp"
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <algorithm>
#include <array>
#include <cstring>
#include <iostream>
#include <random>
#include <stdexcept>

Image reference(const Image& state) {
    Image output{state.width, state.height, ImagePixels(state.pixels.size(), 0)};
    std::vector<std::size_t> stack;
    for (std::size_t i = 0; i < state.pixels.size(); ++i) {
        if (state.pixels[i] == 255) {
            output.pixels[i] = 255;
            stack.push_back(i);
        }
    }
    while (!stack.empty()) {
        const auto i = stack.back();
        stack.pop_back();
        const int x = static_cast<int>(i % state.width);
        const int y = static_cast<int>(i / state.width);
        for (int dy = -1; dy <= 1; ++dy) {
            for (int dx = -1; dx <= 1; ++dx) {
                const int nx = x + dx;
                const int ny = y + dy;
                if (nx < 0 || nx >= state.width || ny < 0 || ny >= state.height) continue;
                const auto n = static_cast<std::size_t>(ny) * state.width + nx;
                if (state.pixels[n] != 0 && output.pixels[n] == 0) {
                    output.pixels[n] = 255;
                    stack.push_back(n);
                }
            }
        }
    }
    return output;
}

int main() {
    @autoreleasepool {
        try {
            id<MTLDevice> device = MTLCreateSystemDefaultDevice();
            if (!device) throw std::runtime_error("No Metal GPU found");
            id<MTLCommandQueue> queue = [device newCommandQueue];
            NSError* error = nil;
            id<MTLLibrary> library = [device newLibraryWithURL:[NSURL fileURLWithPath:@METAL_LIBRARY_PATH] error:&error];
            if (!library) throw std::runtime_error("Could not load Metal library");
            std::array<id<MTLComputePipelineState>, 4> pipelines;
            NSArray<NSString*>* names = @[@"canny_components_init", @"canny_components_merge", @"canny_components_mark", @"canny_components_finish"];
            for (int i = 0; i < 4; ++i) {
                pipelines[i] = [device newComputePipelineStateWithFunction:[library newFunctionWithName:names[i]] error:&error];
                if (!pipelines[i]) throw std::runtime_error("Could not create Canny pipeline");
            }
            std::size_t checked = 0;
            auto check = [&](const Image& state, const std::string& name, int repeats) {
                const Image expected = reference(state);
                const int count = static_cast<int>(state.pixels.size());
                id<MTLBuffer> input = [device newBufferWithBytes:state.pixels.data() length:count options:MTLResourceStorageModeShared];
                id<MTLBuffer> labels = [device newBufferWithLength:count * sizeof(unsigned) options:MTLResourceStorageModeShared];
                id<MTLBuffer> strong = [device newBufferWithLength:count * sizeof(unsigned) options:MTLResourceStorageModeShared];
                id<MTLBuffer> output = [device newBufferWithLength:count options:MTLResourceStorageModeShared];
                for (int repeat = 0; repeat < repeats; ++repeat) {
                    id<MTLCommandBuffer> command = [queue commandBuffer];
                    for (int pass = 0; pass < 4; ++pass) {
                        id<MTLComputeCommandEncoder> encoder = [command computeCommandEncoder];
                        [encoder setComputePipelineState:pipelines[pass]];
                        [encoder setBuffer:input offset:0 atIndex:0];
                        [encoder setBuffer:labels offset:0 atIndex:1];
                        if (pass == 1) {
                            [encoder setBytes:&state.width length:sizeof(int) atIndex:2];
                            [encoder setBytes:&state.height length:sizeof(int) atIndex:3];
                        } else {
                            [encoder setBuffer:strong offset:0 atIndex:2];
                            if (pass == 2) {
                                [encoder setBytes:&state.width length:sizeof(int) atIndex:3];
                                [encoder setBytes:&state.height length:sizeof(int) atIndex:4];
                            } else {
                                if (pass == 3) [encoder setBuffer:output offset:0 atIndex:3];
                                [encoder setBytes:&count length:sizeof(int) atIndex:pass == 3 ? 4 : 3];
                            }
                        }
                        [encoder dispatchThreads:pass == 1 ? MTLSizeMake(state.width, state.height, 1) : MTLSizeMake(count, 1, 1)
                           threadsPerThreadgroup:pass == 1 ? MTLSizeMake(16, 16, 1) : MTLSizeMake(256, 1, 1)];
                        [encoder endEncoding];
                    }
                    [command commit];
                    [command waitUntilCompleted];
                    if (command.status == MTLCommandBufferStatusError) throw std::runtime_error("Canny GPU execution failed");
                    if (std::memcmp(expected.pixels.data(), output.contents, count) != 0) throw std::runtime_error(name + " differs from BFS");
                    ++checked;
                }
            };
            std::mt19937 random(20261126);
            for (auto [width, height] : {std::pair{1, 1}, {1, 1025}, {1025, 1}, {17, 19}, {131, 130}, {513, 257}}) {
                for (int density : {0, 10, 50, 90, 100}) {
                    Image state{width, height, ImagePixels(static_cast<std::size_t>(width) * height)};
                    for (int trial = 0; trial < 8; ++trial) {
                        for (auto& pixel : state.pixels) pixel = random() % 100 < density ? random() % 13 == 0 ? 255 : 128 : 0;
                        check(state, "random", 3);
                    }
                }
                Image weak{width, height, ImagePixels(static_cast<std::size_t>(width) * height, 128)};
                check(weak, "all weak", 2);
                weak.pixels.back() = 255;
                check(weak, "dense connected", 10);
            }
            Image diagonal{259, 259, ImagePixels(259 * 259, 0)};
            for (int i = 0; i < 259; ++i) diagonal.pixels[i * 259 + i] = 128;
            diagonal.pixels.back() = 255;
            check(diagonal, "diagonal", 20);
            Image snake{1025, 513, ImagePixels(1025 * 513, 0)};
            for (int y = 0; y < snake.height; y += 4) {
                for (int x = 0; x < snake.width; ++x) snake.pixels[y * snake.width + x] = 128;
                if (y + 4 < snake.height) {
                    const int x = y % 8 == 0 ? snake.width - 1 : 0;
                    for (int dy = 1; dy <= 4; ++dy) snake.pixels[(y + dy) * snake.width + x] = 128;
                }
            }
            snake.pixels.front() = 255;
            check(snake, "long snake", 20);
            std::cout << "Passed " << checked << " direct hysteresis checks against BFS" << std::endl;
            return 0;
        } catch (const std::exception& error) {
            std::cerr << error.what() << std::endl;
            return 1;
        }
    }
}
