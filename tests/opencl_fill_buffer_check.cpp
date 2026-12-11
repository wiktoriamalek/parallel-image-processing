#define CL_TARGET_OPENCL_VERSION 120
#include <OpenCL/opencl.h>
#include <cstdio>
#include <vector>
#include <algorithm>
int main() {
    cl_platform_id platform; clGetPlatformIDs(1, &platform, nullptr);
    cl_device_id device; clGetDeviceIDs(platform, CL_DEVICE_TYPE_GPU, 1, &device, nullptr);
    cl_int e; cl_context ctx = clCreateContext(nullptr, 1, &device, nullptr, nullptr, &e);
    cl_command_queue q = clCreateCommandQueue(ctx, device, 0, &e);
    int bad_total = 0, runs = 0;
    for (size_t count : {256u, 1024u, 4096u, 65536u}) {
        for (int trial = 0; trial < 50; ++trial) {
            cl_mem buf = clCreateBuffer(ctx, CL_MEM_READ_WRITE, count * 4, nullptr, &e);
            std::vector<cl_uint> junk(count, 0xDEADBEEF);
            clEnqueueWriteBuffer(q, buf, CL_TRUE, 0, count * 4, junk.data(), 0, nullptr, nullptr);
            cl_uint zero = 0;
            cl_int fe = clEnqueueFillBuffer(q, buf, &zero, sizeof(zero), 0, count * 4, 0, nullptr, nullptr);
            std::vector<cl_uint> out(count, 1);
            clEnqueueReadBuffer(q, buf, CL_TRUE, 0, count * 4, out.data(), 0, nullptr, nullptr);
            int bad = 0; for (auto v : out) bad += v != 0;
            if (fe != CL_SUCCESS || bad) { if (bad_total < 3) printf("count %zu: status %d, nonzero %d, first values %08x %08x %08x, unchanged %d\n", count, fe, bad, out[0], out[1], out[count-1], (int)std::count(out.begin(), out.end(), 0xDEADBEEFu)); bad_total++; }
            runs++;
            clReleaseMemObject(buf);
        }
    }
    printf("runs %d, failed %d\n", runs, bad_total);
}
