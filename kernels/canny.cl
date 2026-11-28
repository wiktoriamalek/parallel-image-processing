#define WEAK_EDGE 128
#define STRONG_EDGE 255
#define TAN_22_5_DEGREES 27146
#define FIXED_POINT_ONE 65536

__kernel void canny_gauss(__global const uchar* input, __global uchar* blurred, int width, int height)
{
    const int x = get_global_id(0);
    const int y = get_global_id(1);
    if (x >= width || y >= height) {
        return;
    }
    const int index = y * width + x;
    if (x == 0 || y == 0 || x == width - 1 || y == height - 1) {
        blurred[index] = input[index];
        return;
    }
    __global const uchar* p = input + index;
    const int sum = p[-width - 1] + 2 * p[-width] + p[-width + 1] +
                    2 * p[-1] + 4 * p[0] + 2 * p[1] +
                    p[width - 1] + 2 * p[width] + p[width + 1];
    blurred[index] = (uchar)((sum + 8) / 16);
}

__kernel void canny_gradient(__global const uchar* blurred, __global int* magnitude, __global uchar* sector,
                             int width, int height)
{
    const int x = get_global_id(0);
    const int y = get_global_id(1);
    if (x >= width || y >= height) {
        return;
    }
    const int index = y * width + x;
    if (x == 0 || y == 0 || x == width - 1 || y == height - 1) {
        magnitude[index] = 0;
        sector[index] = 0;
        return;
    }
    __global const uchar* p = blurred + index;
    const int gx = (p[-width + 1] + 2 * p[1] + p[width + 1]) - (p[-width - 1] + 2 * p[-1] + p[width - 1]);
    const int gy = (p[width - 1] + 2 * p[width] + p[width + 1]) - (p[-width - 1] + 2 * p[-width] + p[-width + 1]);
    magnitude[index] = gx * gx + gy * gy;
    const int ax = (int)abs(gx);
    const int ay = (int)abs(gy);
    uchar direction;
    if (ay * FIXED_POINT_ONE < TAN_22_5_DEGREES * ax) {
        direction = 0;
    } else if (ax * FIXED_POINT_ONE <= TAN_22_5_DEGREES * ay) {
        direction = 2;
    } else {
        direction = (gx > 0) == (gy > 0) ? 1 : 3;
    }
    sector[index] = direction;
}

__kernel void canny_suppress(__global const int* magnitude, __global const uchar* sector, __global uchar* state,
                             int width, int height, int lowSquared, int highSquared)
{
    const int x = get_global_id(0);
    const int y = get_global_id(1);
    if (x >= width || y >= height) {
        return;
    }
    const int index = y * width + x;
    if (x == 0 || y == 0 || x == width - 1 || y == height - 1) {
        state[index] = 0;
        return;
    }
    const int direction = sector[index];
    const int offset = direction == 0 ? 1 : direction == 1 ? width + 1 : direction == 2 ? width : width - 1;
    const int candidate = magnitude[index];
    uchar value = 0;
    if (candidate > magnitude[index - offset] && candidate >= magnitude[index + offset]) {
        value = candidate >= highSquared ? STRONG_EDGE : candidate >= lowSquared ? WEAK_EDGE : 0;
    }
    state[index] = value;
}

uint canny_root(volatile __global uint* labels, uint node)
{
    uint parent = atomic_add(labels + node, 0u);
    while (parent != node) {
        const uint grandparent = atomic_add(labels + parent, 0u);
        atomic_min(labels + node, grandparent);
        node = parent;
        parent = grandparent;
    }
    return node;
}

void canny_union(volatile __global uint* labels, uint a, uint b)
{
    for (;;) {
        a = canny_root(labels, a);
        b = canny_root(labels, b);
        if (a == b) return;
        const uint lower = min(a, b);
        const uint upper = max(a, b);
        if (atomic_cmpxchg(labels + upper, upper, lower) == upper) return;
    }
}

__kernel void canny_components_init(__global uint* labels, __global uint* strong, int width, int height)
{
    const int x = get_global_id(0);
    const int y = get_global_id(1);
    if (x >= width || y >= height) return;
    const uint i = y * width + x;
    labels[i] = i;
    strong[i] = 0;
}

__kernel void canny_components_merge(__global const uchar* state, volatile __global uint* labels, int width, int height)
{
    const int x = get_global_id(0);
    const int y = get_global_id(1);
    if (x >= width || y >= height) return;
    const uint i = y * width + x;
    if (state[i] != WEAK_EDGE) return;
    if (x > 0 && state[i - 1] == WEAK_EDGE) canny_union(labels, i, i - 1);
    if (y == 0) return;
    if (x > 0 && state[i - width - 1] == WEAK_EDGE) canny_union(labels, i, i - width - 1);
    if (state[i - width] == WEAK_EDGE) canny_union(labels, i, i - width);
    if (x + 1 < width && state[i - width + 1] == WEAK_EDGE) canny_union(labels, i, i - width + 1);
}

__kernel void canny_components_mark(__global const uchar* state, volatile __global uint* labels,
                                    volatile __global uint* strong, int width, int height)
{
    const int x = get_global_id(0);
    const int y = get_global_id(1);
    if (x >= width || y >= height) return;
    const uint i = y * width + x;
    if (state[i] != WEAK_EDGE) return;
    for (int dy = -1; dy <= 1; ++dy) {
        for (int dx = -1; dx <= 1; ++dx) {
            const int nx = x + dx;
            const int ny = y + dy;
            if (nx >= 0 && nx < width && ny >= 0 && ny < height && state[ny * width + nx] == STRONG_EDGE) {
                atomic_or(strong + canny_root(labels, i), 1u);
                return;
            }
        }
    }
}

__kernel void canny_components_finish(__global const uchar* state, volatile __global uint* labels,
                                      __global const uint* strong, __global uchar* output, int width, int height)
{
    const int x = get_global_id(0);
    const int y = get_global_id(1);
    if (x >= width || y >= height) return;
    const uint i = y * width + x;
    output[i] = state[i] == STRONG_EDGE || (state[i] == WEAK_EDGE && strong[canny_root(labels, i)] != 0) ? 255 : 0;
}
