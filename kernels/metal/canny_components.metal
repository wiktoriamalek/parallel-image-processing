#include <metal_stdlib>

using namespace metal;

uint canny_root(device atomic_uint* labels, uint node)
{
    uint parent = atomic_load_explicit(labels + node, memory_order_relaxed);
    while (parent != node) {
        const uint grandparent = atomic_load_explicit(labels + parent, memory_order_relaxed);
        atomic_fetch_min_explicit(labels + node, grandparent, memory_order_relaxed);
        node = parent;
        parent = grandparent;
    }
    return node;
}

void canny_union(device atomic_uint* labels, uint a, uint b)
{
    for (;;) {
        a = canny_root(labels, a);
        b = canny_root(labels, b);
        if (a == b) return;
        const uint lower = min(a, b);
        uint upper = max(a, b);
        if (atomic_compare_exchange_weak_explicit(labels + upper, &upper, lower,
                                                  memory_order_relaxed, memory_order_relaxed)) return;
    }
}

kernel void canny_components_init(
    device const uchar* state [[buffer(0)]],
    device uint* labels [[buffer(1)]],
    device uint* strong [[buffer(2)]],
    constant int& count [[buffer(3)]],
    uint i [[thread_position_in_grid]])
{
    if (i >= uint(count)) return;
    labels[i] = i;
    strong[i] = 0;
}

kernel void canny_components_merge(
    device const uchar* state [[buffer(0)]],
    device atomic_uint* labels [[buffer(1)]],
    constant int& width [[buffer(2)]],
    constant int& height [[buffer(3)]],
    uint2 position [[thread_position_in_grid]])
{
    const int x = position.x;
    const int y = position.y;
    if (x >= width || y >= height) return;
    const uint i = y * width + x;
    if (state[i] != 128) return;
    if (x > 0 && state[i - 1] == 128) canny_union(labels, i, i - 1);
    if (y == 0) return;
    if (x > 0 && state[i - width - 1] == 128) canny_union(labels, i, i - width - 1);
    if (state[i - width] == 128) canny_union(labels, i, i - width);
    if (x + 1 < width && state[i - width + 1] == 128) canny_union(labels, i, i - width + 1);
}

kernel void canny_components_mark(
    device const uchar* state [[buffer(0)]],
    device atomic_uint* labels [[buffer(1)]],
    device atomic_uint* strong [[buffer(2)]],
    constant int& width [[buffer(3)]],
    constant int& height [[buffer(4)]],
    uint i [[thread_position_in_grid]])
{
    if (i >= uint(width * height) || state[i] != 128) return;
    const int x = i % width;
    const int y = i / width;
    for (int dy = -1; dy <= 1; ++dy) {
        for (int dx = -1; dx <= 1; ++dx) {
            const int nx = x + dx;
            const int ny = y + dy;
            if (nx >= 0 && nx < width && ny >= 0 && ny < height && state[ny * width + nx] == 255) {
                atomic_store_explicit(strong + canny_root(labels, i), 1u, memory_order_relaxed);
                return;
            }
        }
    }
}

kernel void canny_components_finish(
    device const uchar* state [[buffer(0)]],
    device atomic_uint* labels [[buffer(1)]],
    device const uint* strong [[buffer(2)]],
    device uchar* output [[buffer(3)]],
    constant int& count [[buffer(4)]],
    uint i [[thread_position_in_grid]])
{
    if (i >= uint(count)) return;
    output[i] = state[i] == 255 || (state[i] == 128 && strong[canny_root(labels, i)] != 0) ? 255 : 0;
}
