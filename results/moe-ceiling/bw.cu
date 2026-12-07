// Plain DRAM read bandwidth on this card: sum a large buffer with 16-byte loads.
// Also a "chunked" pattern: 40 kernels each reading its own N-MB slice (like 40 layers of
// expert weights), captured in one graph, to show what a per-layer kernel of that size reaches.
#include <cstdio>
#include <cuda_runtime.h>
#include <vector>
#include <algorithm>
#define CK(x) do { cudaError_t e = (x); if (e) { printf("err %s line %d\n", cudaGetErrorString(e), __LINE__); return 1; } } while (0)

__global__ void rd(const uint4* __restrict__ p, size_t n, unsigned* out) {
    unsigned acc = 0;
    for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x) {
        uint4 v = __ldcs(p + i);
        acc ^= v.x ^ v.y ^ v.z ^ v.w;
    }
    if (acc == 0x12345678u) *out = acc;
}

int main() {
    const size_t total = size_t(4) << 30;  // 4 GiB
    char* buf; unsigned* out;
    CK(cudaMalloc(&buf, total)); CK(cudaMalloc(&out, 4));
    CK(cudaMemset(buf, 1, total));
    cudaStream_t s; CK(cudaStreamCreate(&s));
    cudaEvent_t a, b; cudaEventCreate(&a); cudaEventCreate(&b);
    int sms; cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, 0);
    auto time_it = [&](auto&& f) {
        std::vector<float> t;
        for (int i = 0; i < 3; ++i) f();
        for (int i = 0; i < 15; ++i) {
            cudaEventRecord(a, s); f(); cudaEventRecord(b, s); cudaEventSynchronize(b);
            float ms; cudaEventElapsedTime(&ms, a, b); t.push_back(ms);
        }
        std::sort(t.begin(), t.end());
        return t[t.size() / 2];
    };
    // 1. one big read
    for (int bpsm : {4, 8, 16}) {
        float ms = time_it([&] { rd<<<sms * bpsm, 256, 0, s>>>((const uint4*)buf, total / 16, out); });
        printf("big read 4 GiB, %d blocks/SM: %.3f ms  %.1f GB/s\n", bpsm, ms, total / (ms * 1e6));
    }
    // 2. 40 kernels x chunk MB, distinct slices, in one graph
    for (double mb : {4.7, 9.4, 13.5, 20.0, 30.0, 45.0}) {
        size_t cb = size_t(mb * 1e6) / 16 * 16;
        cudaGraph_t g; cudaGraphExec_t ge;
        CK(cudaStreamBeginCapture(s, cudaStreamCaptureModeThreadLocal));
        for (int l = 0; l < 40; ++l)
            rd<<<sms * 8, 256, 0, s>>>((const uint4*)(buf + size_t(l) * cb * 2 % (total - cb)), cb / 16, out);
        CK(cudaStreamEndCapture(s, &g));
        CK(cudaGraphInstantiate(&ge, g, 0));
        float ms = time_it([&] { cudaGraphLaunch(ge, s); });
        printf("40 x %.1f MB slices (graph): %.3f ms = %.2f us/kernel  %.1f GB/s\n", mb, ms, ms * 1e3 / 40,
               40.0 * cb / (ms * 1e6));
    }
    CK(cudaGetLastError());
    return 0;
}
