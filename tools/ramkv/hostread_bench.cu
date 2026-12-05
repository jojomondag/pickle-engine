// Micro-benchmark: GPU kernel gathering random 1 KiB chunks from (a) device memory,
// (b) mapped pinned host memory read directly by the kernel, (c) host gather + cudaMemcpyAsync.
#include <cuda_runtime.h>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>
#include <random>
#define CK(x) do{cudaError_t e=(x); if(e){printf("ERR %s line %d\n",cudaGetErrorString(e),__LINE__); exit(1);} }while(0)
// one CTA per chunk, 64 threads x uint4 (16 B) x 1 pass = 1024 B
__global__ void gather(const uint4* src, const long long* off, uint4* dst) {
    const uint4* s = src + off[blockIdx.x] * 64;
    dst[(long long)blockIdx.x * 64 + threadIdx.x] = s[threadIdx.x];
}
static double now(){ return std::chrono::duration<double,std::micro>(std::chrono::steady_clock::now().time_since_epoch()).count(); }
int main(){
    const size_t GB = 1ull<<30, region = 4*GB, nchunk_total = region/1024;
    void* host; CK(cudaHostAlloc(&host, region, cudaHostAllocPortable|cudaHostAllocMapped));
    memset(host, 1, region);
    void* hostdev; CK(cudaHostGetDevicePointer(&hostdev, host, 0));
    const size_t dregion = 1*GB; void* dev; CK(cudaMalloc(&dev, dregion)); CK(cudaMemset(dev,1,dregion));
    const int MAXC = 16384*4;
    long long *offH, *offD; uint4* dst; void* stage; void* pin;
    CK(cudaMalloc(&offH, MAXC*8)); CK(cudaMalloc(&offD, MAXC*8)); CK(cudaMalloc(&dst, (size_t)MAXC*1024)); CK(cudaMalloc(&stage,(size_t)MAXC*1024));
    CK(cudaHostAlloc(&pin,(size_t)MAXC*1024,cudaHostAllocDefault));
    std::mt19937_64 rng(1); std::vector<long long> oh(MAXC), od(MAXC);
    cudaStream_t st; CK(cudaStreamCreate(&st));
    for (int n : {2048, 8192, 16384, 65536}) {
        double tD=1e18,tH=1e18,tC=1e18,tG=1e18;
        for (int it=0; it<30; ++it) {
            // 4 consecutive chunks per "block" like K/V x 2 heads are separate planes: keep fully random
            for(int i=0;i<n;++i){ oh[i]=rng()%nchunk_total; od[i]=rng()%(dregion/1024);} 
            CK(cudaMemcpy(offH, oh.data(), n*8, cudaMemcpyHostToDevice)); CK(cudaMemcpy(offD, od.data(), n*8, cudaMemcpyHostToDevice));
            CK(cudaStreamSynchronize(st));
            double t=now(); gather<<<n,64,0,st>>>((const uint4*)dev, offD, dst); CK(cudaStreamSynchronize(st)); tD=std::min(tD,now()-t);
            t=now(); gather<<<n,64,0,st>>>((const uint4*)hostdev, offH, dst); CK(cudaStreamSynchronize(st)); tH=std::min(tH,now()-t);
            // host gather (single thread) + one memcpy
            t=now(); for(int i=0;i<n;++i) memcpy((char*)pin+(size_t)i*1024,(char*)host+oh[i]*1024,1024); double g=now()-t; tG=std::min(tG,g);
            t=now(); CK(cudaMemcpyAsync(stage,pin,(size_t)n*1024,cudaMemcpyHostToDevice,st)); CK(cudaStreamSynchronize(st)); tC=std::min(tC,now()-t);
        }
        printf("chunks=%6d (%6.1f MiB): device %7.1f us | kernel reads mapped host %8.1f us (%5.2f GB/s) | host gather 1 thread %7.1f us + memcpy %7.1f us (%5.2f GB/s)\n",
               n, n/1024.0, tD, tH, n*1024.0/tH/1e3, tG, tC, n*1024.0/tC/1e3);
    }
    return 0;
}
