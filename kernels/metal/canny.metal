#include <metal_stdlib>

using namespace metal;

#define WEAK_EDGE 128
#define STRONG_EDGE 255
#define TAN_22_5_DEGREES 27146
#define FIXED_POINT_ONE 65536
#define TRACK_TILE 64
#define TRACK_GROUP 16
#define TRACK_PIXELS (TRACK_TILE / TRACK_GROUP)

kernel void canny_gauss(
    device const uchar* input [[buffer(0)]],
    device uchar* blurred [[buffer(1)]],
    constant int& width [[buffer(2)]],
    constant int& height [[buffer(3)]],
    uint3 gridPosition [[thread_position_in_grid]],
    uint3 localPosition [[thread_position_in_threadgroup]],
    uint3 groupPosition [[threadgroup_position_in_grid]],
    uint3 groupSize [[threads_per_threadgroup]],
    uint3 gridSize [[threads_per_grid]]
)
{
    const int x = gridPosition.x;
    const int y = gridPosition.y;
    if (x >= width || y >= height) {
        return;
    }
    const int index = y * width + x;
    if (x == 0 || y == 0 || x == width - 1 || y == height - 1) {
        blurred[index] = input[index];
        return;
    }
    device const uchar* p = input + index;
    const int sum = p[-width - 1] + 2 * p[-width] + p[-width + 1] +
                    2 * p[-1] + 4 * p[0] + 2 * p[1] +
                    p[width - 1] + 2 * p[width] + p[width + 1];
    blurred[index] = (uchar)((sum + 8) / 16);
}

kernel void canny_gradient(
    device const uchar* blurred [[buffer(0)]],
    device int* magnitude [[buffer(1)]],
    device uchar* sector [[buffer(2)]],
    constant int& width [[buffer(3)]],
    constant int& height [[buffer(4)]],
    uint3 gridPosition [[thread_position_in_grid]],
    uint3 localPosition [[thread_position_in_threadgroup]],
    uint3 groupPosition [[threadgroup_position_in_grid]],
    uint3 groupSize [[threads_per_threadgroup]],
    uint3 gridSize [[threads_per_grid]]
)
{
    const int x = gridPosition.x;
    const int y = gridPosition.y;
    if (x >= width || y >= height) {
        return;
    }
    const int index = y * width + x;
    if (x == 0 || y == 0 || x == width - 1 || y == height - 1) {
        magnitude[index] = 0;
        sector[index] = 0;
        return;
    }
    device const uchar* p = blurred + index;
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

kernel void canny_suppress(
    device const int* magnitude [[buffer(0)]],
    device const uchar* sector [[buffer(1)]],
    device uchar* state [[buffer(2)]],
    constant int& width [[buffer(3)]],
    constant int& height [[buffer(4)]],
    constant int& lowSquared [[buffer(5)]],
    constant int& highSquared [[buffer(6)]],
    uint3 gridPosition [[thread_position_in_grid]],
    uint3 localPosition [[thread_position_in_threadgroup]],
    uint3 groupPosition [[threadgroup_position_in_grid]],
    uint3 groupSize [[threads_per_threadgroup]],
    uint3 gridSize [[threads_per_grid]]
)
{
    const int x = gridPosition.x;
    const int y = gridPosition.y;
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

kernel void canny_track(
    device const uchar* state [[buffer(0)]],
    device atomic_int* changed [[buffer(1)]],
    device const int* previousActive [[buffer(2)]],
    device int* nextActive [[buffer(3)]],
    constant int& width [[buffer(4)]],
    constant int& height [[buffer(5)]],
    constant int& tilesX [[buffer(6)]],
    constant int& tilesY [[buffer(7)]],
    device uchar* nextState [[buffer(8)]],
    uint3 gridPosition [[thread_position_in_grid]],
    uint3 localPosition [[thread_position_in_threadgroup]],
    uint3 groupPosition [[threadgroup_position_in_grid]],
    uint3 groupSize [[threads_per_threadgroup]],
    uint3 gridSize [[threads_per_grid]]
)
{
    threadgroup uchar tile[TRACK_TILE + 2][TRACK_TILE + 2];
    threadgroup atomic_int passChanged;
    threadgroup atomic_int tileGrew;
    const int tileX = groupPosition.x;
    const int tileY = groupPosition.y;
    const int tileIndex = tileY * tilesX + tileX;
    const int localX = localPosition.x;
    const int localY = localPosition.y;
    const int item = localY * TRACK_GROUP + localX;
    const int startX = tileX * TRACK_TILE;
    const int startY = tileY * TRACK_TILE;
    bool active = false;
    for (int dy = -1; dy <= 1; ++dy) {
        for (int dx = -1; dx <= 1; ++dx) {
            const int nx = tileX + dx;
            const int ny = tileY + dy;
            if (nx >= 0 && nx < tilesX && ny >= 0 && ny < tilesY && previousActive[ny * tilesX + nx] != 0) active = true;
        }
    }
    if (!active) {
        for (int j = 0; j < TRACK_PIXELS; ++j) {
            for (int i = 0; i < TRACK_PIXELS; ++i) {
                const int x = startX + localX * TRACK_PIXELS + i;
                const int y = startY + localY * TRACK_PIXELS + j;
                if (x < width && y < height) nextState[y * width + x] = state[y * width + x];
            }
        }
        if (item == 0) nextActive[tileIndex] = 0;
        return;
    }
    for (int i = item; i < (TRACK_TILE + 2) * (TRACK_TILE + 2); i += TRACK_GROUP * TRACK_GROUP) {
        const int row = i / (TRACK_TILE + 2);
        const int column = i % (TRACK_TILE + 2);
        const int x = startX + column - 1;
        const int y = startY + row - 1;
        tile[row][column] = x >= 0 && x < width && y >= 0 && y < height ? state[y * width + x] : 0;
    }
    if (item == 0) atomic_store_explicit(&tileGrew, 0, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (;;) {
        if (item == 0) atomic_store_explicit(&passChanged, 0, memory_order_relaxed);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uchar values[TRACK_PIXELS][TRACK_PIXELS];
        bool grew = false;
        for (int j = 0; j < TRACK_PIXELS; ++j) {
            for (int i = 0; i < TRACK_PIXELS; ++i) {
                const int row = localY * TRACK_PIXELS + j + 1;
                const int column = localX * TRACK_PIXELS + i + 1;
                const uchar value = tile[row][column];
                const bool connected = tile[row - 1][column - 1] == STRONG_EDGE || tile[row - 1][column] == STRONG_EDGE ||
                    tile[row - 1][column + 1] == STRONG_EDGE || tile[row][column - 1] == STRONG_EDGE ||
                    tile[row][column + 1] == STRONG_EDGE || tile[row + 1][column - 1] == STRONG_EDGE ||
                    tile[row + 1][column] == STRONG_EDGE || tile[row + 1][column + 1] == STRONG_EDGE;
                const bool promoted = value == WEAK_EDGE && connected;
                values[j][i] = promoted ? STRONG_EDGE : value;
                grew = grew || promoted;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (int j = 0; j < TRACK_PIXELS; ++j) {
            for (int i = 0; i < TRACK_PIXELS; ++i) {
                tile[localY * TRACK_PIXELS + j + 1][localX * TRACK_PIXELS + i + 1] = values[j][i];
            }
        }
        if (grew) {
            atomic_store_explicit(&passChanged, 1, memory_order_relaxed);
            atomic_store_explicit(&tileGrew, 1, memory_order_relaxed);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const int changedHere = atomic_load_explicit(&passChanged, memory_order_relaxed);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (changedHere == 0) break;
    }
    for (int j = 0; j < TRACK_PIXELS; ++j) {
        for (int i = 0; i < TRACK_PIXELS; ++i) {
            const int x = startX + localX * TRACK_PIXELS + i;
            const int y = startY + localY * TRACK_PIXELS + j;
            if (x < width && y < height) nextState[y * width + x] = tile[localY * TRACK_PIXELS + j + 1][localX * TRACK_PIXELS + i + 1];
        }
    }
    if (item == 0) {
        const int grown = atomic_load_explicit(&tileGrew, memory_order_relaxed);
        nextActive[tileIndex] = grown;
        if (grown != 0) atomic_store_explicit(changed, 1, memory_order_relaxed);
    }
}

kernel void canny_finish(
    device const uchar* state [[buffer(0)]],
    device uchar* output [[buffer(1)]],
    constant int& width [[buffer(2)]],
    constant int& height [[buffer(3)]],
    uint3 gridPosition [[thread_position_in_grid]],
    uint3 localPosition [[thread_position_in_threadgroup]],
    uint3 groupPosition [[threadgroup_position_in_grid]],
    uint3 groupSize [[threads_per_threadgroup]],
    uint3 gridSize [[threads_per_grid]]
)
{
    const int x = gridPosition.x;
    const int y = gridPosition.y;
    if (x >= width || y >= height) {
        return;
    }
    const int index = y * width + x;
    output[index] = state[index] == STRONG_EDGE ? STRONG_EDGE : 0;
}
