#include <metal_stdlib>

using namespace metal;

kernel void threshold_kernel(
    device unsigned char* pixels [[buffer(0)]],
    constant int& threshold [[buffer(1)]],
    constant int& pixelCount [[buffer(2)]],
    uint3 gridPosition [[thread_position_in_grid]]
)
{                              
    size_t i = gridPosition.x;
    if (i >= (size_t)pixelCount) {
        return;
    }
    if (pixels[i] < threshold) {
        pixels[i]=0;
     }
    else
    {
        pixels[i] = 255;
    }
}

kernel void threshold_copy(
    device const uchar* input [[buffer(0)]],
    device uchar* output [[buffer(1)]],
    constant int& threshold [[buffer(2)]],
    constant int& pixelCount [[buffer(3)]],
    uint i [[thread_position_in_grid]]
)
{
    if (i < uint(pixelCount)) output[i] = input[i] < threshold ? 0 : 255;
}
