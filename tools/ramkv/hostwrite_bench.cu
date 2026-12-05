#include <cuda_runtime.h>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>
#include <random>
#define CK(x) do{cudaError_t e=(x); if(e){printf("ERR %s line %d\n",cudaGetErrorString(e),__LINE__); exit(1);} }while(0)
static double now(){ return std::chrono::duration<double,std::micro>(std::chrono::steady_clock::now().time_since_epoch()).count(); }
// few CTAs, each walks `per` chunks one after another (like an attention CTA gathering keys in rounds)
__global__ void walk(const uint4* src, const long long* off, int per, uint4* dst) {
    uint4 acc = make_uint4(0,0,0,0);
    for (int r = 0; r < per; ++r) {
        uint4 v = src[off[blockIdx.x * per + r] * 64 + threadIdx.x];
        acc.x ^= v.x; acc.y += v.y;
    }
    dst[blockIdx.x * 64 + threadIdx.x] = acc;
}
__global__ void scatter(uint4* dstbase, const long long* off, const uint4* src) {
    dstbase[off[blockIdx.x] * 64 + threadIdx.x] = src[(long long)blockIdx.x * 64 + threadIdx.x];
}
int main(){
    const size_t GB = 1ull<<30, region = 12*GB, nchunk = region/1024;
    double t=now(); void* host; CK(cudaHostAlloc(&host, region, cudaHostAllocPortable|cudaHostAllocMapped));
    printf("cudaHostAlloc 12 GiB mapped pinned: %.2f s\n",(now()-t)/1e6);
    t=now(); memset(host,1,region); printf("first touch memset: %.2f s\n",(now()-t)/1e6);
    void* hd; CK(cudaHostGetDevicePointer(&hd, host, 0));
    void* dev; CK(cudaMalloc(&dev, GB)); CK(cudaMemset(dev,1,GB));
    const int N=65536; long long* off; long long* offd; uint4* dst; CK(cudaMalloc(&off,N*8)); CK(cudaMalloc(&offd,N*8)); CK(cudaMalloc(&dst,(size_t)N*1024));
    std::mt19937_64 rng(2); std::vector<long long> o(N), od(N);
    cudaStream_t st; CK(cudaStreamCreate(&st));
    for (int ctas : {16, 64}) for (int per : {64, 512}) {
        double tD=1e18,tH=1e18;
        for(int it=0;it<20;++it){ for(int i=0;i<ctas*per;++i){o[i]=rng()%nchunk; od[i]=rng()%(GB/1024);} 
            CK(cudaMemcpy(off,o.data(),ctas*per*8,cudaMemcpyHostToDevice)); CK(cudaMemcpy(offd,od.data(),ctas*per*8,cudaMemcpyHostToDevice));
            t=now(); walk<<<ctas,64,0,st>>>((const uint4*)dev,offd,per,dst); CK(cudaStreamSynchronize(st)); tD=std::min(tD,now()-t);
            t=now(); walk<<<ctas,64,0,st>>>((const uint4*)hd,off,per,dst); CK(cudaStreamSynchronize(st)); tH=std::min(tH,now()-t); }
        printf("sequential walk: %2d CTAs x %3d chunks (%.1f MiB): device %7.1f us | mapped host %8.1f us (%.2f us per round)\n", ctas, per, ctas*per/1024.0, tD, tH, tH/per);
    }
    for (int n : {16384, 65536}) { double tS=1e18,tC=1e18; void* pin; CK(cudaHostAlloc(&pin,(size_t)n*1024,cudaHostAllocDefault));
        for(int it=0;it<20;++it){ for(int i=0;i<n;++i) o[i]=(rng()%(nchunk/n))*n+i; // distinct targets
            CK(cudaMemcpy(off,o.data(),n*8,cudaMemcpyHostToDevice));
            t=now(); scatter<<<n,64,0,st>>>((uint4*)hd,off,dst); CK(cudaStreamSynchronize(st)); tS=std::min(tS,now()-t);
            t=now(); CK(cudaMemcpyAsync(pin,dst,(size_t)n*1024,cudaMemcpyDeviceToHost,st)); CK(cudaStreamSynchronize(st)); tC=std::min(tC,now()-t); }
        printf("write to RAM %5.0f MiB: kernel writes mapped host %8.1f us (%.1f GB/s) | cudaMemcpy D2H %8.1f us (%.1f GB/s)\n", n/1024.0, tS, n*1024.0/tS/1e3, tC, n*1024.0/tC/1e3); }
    return 0;
}
