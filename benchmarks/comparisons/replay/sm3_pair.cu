// replay.sh verifies upstream inputs before extracting the digest primitives.
#include "backends/cuda/sm3/sm3_cuda.cu"
#include <openssl/evp.h>
#include <chrono>
#include <algorithm>
#include <vector>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <omp.h>
#include "digest_only.cuh"

#define CHECK_CUDA(op) do { auto e_ = (op); if(e_!=cudaSuccess) { \
  std::fprintf(stderr,"%s:%d %s: %s\n",__FILE__,__LINE__,#op,cudaGetErrorString(e_)); std::exit(2); } } while (0)

using Byte = unsigned char;
// The original entry handles one message only. Index the caller's independent
// messages without changing the upstream implementation of SM3.
__global__ void ref_full(const Byte *in, Byte *out, int bytes, int count) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= count) return;
    sm3_ctx c;
    sm3_init(&c);
    sm3_update(&c, in + size_t(idx)*bytes, bytes);
    sm3_final(out + size_t(idx)*32, &c);
}
__global__ void ref_block(const Byte *in, Byte *out, int count) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= count) return;
    sm3_ctx c;
    sm3_init(&c);
    memcpy(c.x.b, in + size_t(idx)*64, 64);
    sm3_compress(&c);
    for (int j=0;j<8;++j)
        reinterpret_cast<unsigned int*>(out)[size_t(idx)*8+j]=bswap32(c.s[j]);
}
static void run(int bytes, bool raw, int trial, int rounds, int sms, bool with_copy) {
    constexpr size_t total = 64u << 20;
    const int count = int(total / bytes);
    const size_t olen = size_t(count)*32u;
    std::vector<Byte> msg(total), result(olen), oracle(olen);
    std::mt19937 rng(73037+trial);
    for(size_t i=0;i<total;i+=4) {
        uint32_t n = rng();
        std::memcpy(msg.data()+i,&n,sizeof(n));
    }
    // Use exactly one pre-padded block per 55-byte message for the raw
    // compression comparison. This lets OpenSSL check all internal states.
    #pragma omp parallel num_threads(8)
    {
        EVP_MD_CTX* ctx=EVP_MD_CTX_new();
        const EVP_MD* alg=EVP_sm3();
        #pragma omp for schedule(static)
        for(int i=0;i<count;++i) {
            auto p=msg.data()+size_t(i)*bytes;
            if(raw) { p[55]=128; std::memset(p+56,0,6); p[62]=1; p[63]=184; }
            unsigned int len=0;
            if(!ctx || EVP_DigestInit_ex(ctx,alg,nullptr)!=1 ||
               EVP_DigestUpdate(ctx,p,raw?55:bytes)!=1 ||
               EVP_DigestFinal_ex(ctx,oracle.data()+size_t(i)*32,&len)!=1 || len!=32) std::abort();
        }
        EVP_MD_CTX_free(ctx);
    }
    Byte *input=nullptr,*dst=nullptr;
    CHECK_CUDA(cudaMalloc(&input,total));
    CHECK_CUDA(cudaMalloc(&dst,olen));
    CHECK_CUDA(cudaMemcpy(input,msg.data(),total,cudaMemcpyHostToDevice));
    cudaEvent_t start,stop;
    CHECK_CUDA(cudaEventCreate(&start)); CHECK_CUDA(cudaEventCreate(&stop));
    const char* scope = raw ? "compress64" : with_copy ? "full1024_copy" : "full1024";
    for(int rep=-4;rep<rounds;++rep) {
        double elapsed[2]={};
        int first = (rep+4+trial)&1;
        for(int slot=0;slot<2;++slot) {
            int upstream=slot^first;
            CHECK_CUDA(cudaMemset(dst, (rep+10)*3+slot, olen));
            CHECK_CUDA(cudaDeviceSynchronize());
            auto t0=std::chrono::steady_clock::now();
            if(with_copy) CHECK_CUDA(cudaMemcpy(input,msg.data(),total,cudaMemcpyHostToDevice));
            else CHECK_CUDA(cudaEventRecord(start));
            if (upstream) {
                if(raw) ref_block<<<(count+255)/256,256>>>(input,dst,count);
                else ref_full<<<(count+255)/256,256>>>(input,dst,bytes,count);
            } else {
                if(raw) guomi::sm3::k_sm3_compress_batch_64b<<<(count+255)/256,256>>>(
                    reinterpret_cast<uint4*>(input),reinterpret_cast<uint4*>(dst),count);
                else guomi::sm3::detail::launch_sm3_uniform_128b_dev(
                    0,nullptr,nullptr,nullptr,nullptr,nullptr,input,bytes,dst,count,sms);
            }
            CHECK_CUDA(cudaGetLastError());
            if(!with_copy) {
                CHECK_CUDA(cudaEventRecord(stop)); CHECK_CUDA(cudaEventSynchronize(stop));
                float ms = 0;
                CHECK_CUDA(cudaEventElapsedTime(&ms,start,stop));
                elapsed[upstream]=ms;
            }
            CHECK_CUDA(cudaMemcpy(result.data(),dst,olen,cudaMemcpyDeviceToHost));
            if(with_copy) elapsed[upstream]=std::chrono::duration<double,std::milli>(
                std::chrono::steady_clock::now()-t0).count();
            if(result!=oracle || !(elapsed[upstream]>0)) {
                auto pos=std::mismatch(result.begin(),result.end(),oracle.begin()).first-result.begin();
                std::fprintf(stderr,"FAIL %s upstream=%d rep=%d pos=%zu\n",scope,upstream,rep,size_t(pos));
                std::exit(4);
            }
        }
        if(rep>=0) std::printf("%d,%s,%d,%d,%d,%s,%.9f,%.9f,%zu,1\n",trial,scope,count,bytes,rep,
                               first?"firefrogliu":"opensmx",elapsed[0],elapsed[1],olen);
        std::fflush(stdout);
    }
    CHECK_CUDA(cudaEventDestroy(start));CHECK_CUDA(cudaEventDestroy(stop));
    CHECK_CUDA(cudaFree(input));CHECK_CUDA(cudaFree(dst));
}
int main(int argc,char**argv){
    int trial=argc>1?std::atoi(argv[1]):1, rounds=argc>2?std::atoi(argv[2]):12;
    cudaDeviceProp prop{};
    CHECK_CUDA(cudaGetDeviceProperties(&prop,0));
    std::fprintf(stderr,"%s, %s\n",prop.name,OpenSSL_version(OPENSSL_VERSION));
    std::puts("trial,scope,count,bytes,round,first,opensmx_ms,upstream_ms,checked_bytes_per_impl,verified");
    if (trial%2==1) run(64,true,trial,rounds,prop.multiProcessorCount,false);
    run(1024,false,trial,rounds,prop.multiProcessorCount,false);
    run(1024,false,trial,rounds,prop.multiProcessorCount,true);
    if (trial%2==0) run(64,true,trial,rounds,prop.multiProcessorCount,false);
}
