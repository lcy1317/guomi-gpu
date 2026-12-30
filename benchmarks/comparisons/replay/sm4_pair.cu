#include <openssl/evp.h>
#include <openssl/crypto.h>
#include <cstdio>
#include <cstdlib>
#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstring>
#include <vector>
#include "backends/cuda/sm4/sm4_cuda.cu"

void syd_launch(uint8_t*,uint8_t*,uint32_t*,uint8_t*,size_t,cudaStream_t);
void syd_expand(uint32_t*, const uint8_t*);
int syd_kernel_regs();
bool syd_public(const uint8_t*,uint8_t*,size_t,const uint8_t*,const uint8_t*);

#define CU_OK(call) do { const auto e_=(call); if(e_!=cudaSuccess){ \
 std::fprintf(stderr,"Failed at %d, %s: %s\n",__LINE__,#call,cudaGetErrorString(e_));return 2;} }while(false)
#define REQUIRE(call) do { if(!(call)){ std::fprintf(stderr,"Failed at %d, %s\n",__LINE__,#call);return 3;} }while(false)

static void write_be(uint8_t *p, uint32_t x) {
    for(int j=3;j>=0;--j){p[j]=uint8_t(x);x>>=8;}
}
static void fingerprint(const char*label, const std::vector<uint8_t>& a) {
    uint8_t hash[EVP_MAX_MD_SIZE]; unsigned n=0;
    if(!EVP_Digest(a.data(),a.size(),hash,&n,EVP_sha256(),nullptr)) std::abort();
    std::fprintf(stderr,"%s.sha256=",label);
    for(unsigned k=0;k<n;k++) std::fprintf(stderr,"%02x",hash[k]);
    std::fputc('\n',stderr);
}
int main(int argc, char**argv) {
    const int mib=argc>1?std::atoi(argv[1]):108;
    const int runs=argc>2?std::atoi(argv[2]):10;
    const char* mode=argc>3?argv[3]:"both";
    const bool resident=std::strcmp(mode,"resident")==0 || std::strcmp(mode,"both")==0;
    const bool host=std::strcmp(mode,"public")==0 || std::strcmp(mode,"both")==0;
    REQUIRE(argc<=4 && mib>=1 && mib<=512 && runs>=10 && runs<=1000 && !(runs%2) && (resident||host));
    constexpr int warmup=4;
    const size_t n=size_t(mib)<<20, blocks=n/16;
    cudaDeviceProp prop{}; int driver=0, runtime=0;
    CU_OK(cudaSetDevice(0)); CU_OK(cudaGetDeviceProperties(&prop,0)); CU_OK(cudaDriverGetVersion(&driver)); CU_OK(cudaRuntimeGetVersion(&runtime));
    REQUIRE(prop.maxThreadsPerBlock==1024 && blocks%1024==0 && prop.multiProcessorCount>0);
    const int grid=prop.multiProcessorCount*12;
    int regs=syd_kernel_regs(); REQUIRE(regs>0);
    std::fprintf(stderr,"SM4-CTR32 %s, sm=%d%d, driver=%d runtime=%d, %s, %d MiB, %d warmups and %d measured rounds per arm, OpenSMX grid=%dx512, sydnash grid=%zux1024 regs=%d\n",
                 prop.name,prop.major,prop.minor,driver,runtime,OpenSSL_version(OPENSSL_VERSION),mib,warmup,runs,grid,blocks/1024,regs);
    // Synthetic known-answer benchmark data only.
    const uint8_t key[16]={0x01,0x23,0x45,0x67,0x89,0xab,0xcd,0xef,0xfe,0xdc,0xba,0x98,0x76,0x54,0x32,0x10};
    const uint32_t ctr[4]={0x98761234u,0xCDEFF00Du,0x28374655u,0x17629B42u};
    uint8_t iv[16], after[16], check[16];
    for(int i=0;i<4;i++) write_be(iv+4*i,ctr[i]);
    REQUIRE(blocks<=UINT32_MAX-ctr[3]);
    std::memcpy(after,iv,16);write_be(after+12,ctr[3]+uint32_t(blocks));
    std::vector<uint8_t> src(n), dst(n), ref(n+EVP_MAX_BLOCK_LENGTH);
    uint32_t s=0x85a73192u;
    for(size_t j=0;j<n;j+=4){ s^=s<<13;s^=s>>17;s^=s<<5;write_be(src.data()+j,s); }
    EVP_CIPHER_CTX* ctx=EVP_CIPHER_CTX_new(); REQUIRE(ctx);
    int a=0,b=0;
    REQUIRE(EVP_EncryptInit_ex(ctx,EVP_sm4_ctr(),nullptr,key,iv)==1);
    REQUIRE(EVP_EncryptUpdate(ctx,ref.data(),&a,src.data(),int(n))==1);
    REQUIRE(EVP_EncryptFinal_ex(ctx,ref.data()+a,&b)==1 && a+b==int(n));
    EVP_CIPHER_CTX_free(ctx);ref.resize(n);
    fingerprint("plaintext",src);fingerprint("expected",ref);
    cudaStream_t stream=nullptr;
    cudaEvent_t begin=nullptr,end=nullptr;
    uint8_t *input=nullptr, *output=nullptr, *d_ctr=nullptr;uint32_t *d_rk=nullptr;
    if(resident){
        uint32_t rk[32], rk2[32];
        guomi::sm4::sm4_set_key_cpu(key,rk,false);
        syd_expand(rk2,key); REQUIRE(!std::memcmp(rk,rk2,sizeof rk));
        guomi::sm4::upload_sm4_tables(rk);
        CU_OK(cudaMalloc(&input,n));CU_OK(cudaMalloc(&output,n));
        CU_OK(cudaMalloc(&d_ctr,16)); CU_OK(cudaMalloc(&d_rk,sizeof rk2));
        CU_OK(cudaMemcpy(d_rk,rk2,sizeof rk2,cudaMemcpyHostToDevice));
        CU_OK(cudaMemcpy(input,src.data(),n,cudaMemcpyHostToDevice));
        CU_OK(cudaStreamCreateWithFlags(&stream,cudaStreamNonBlocking));
        CU_OK(cudaEventCreate(&begin));CU_OK(cudaEventCreate(&end));
        CU_OK(cudaDeviceSynchronize());
    }
    std::puts("mode,impl,phase,round,position,payload_bytes,ms,gbps,verified_bytes");
    for(int scope=0;scope<2;++scope){
        if((!scope&&!resident)||(scope&&!host))continue;
        const char* scope_name=scope?"public":"resident";
        double tim[2]={0,0}; // 0 upstream, 1 OpenSMX
        for(int round=-warmup;round<runs;round++)for(int pos=0;pos<2;pos++){
            const int own=((round+warmup)&1)^pos;
            const char* name=own?(scope?"opensmx_ctr32":"opensmx_0bc"):"sydnash";
            std::memset(dst.data(),0xa5,n);
            double ms=0;
            if(!scope) {
                CU_OK(cudaMemsetAsync(output,0x5a,n,stream));
                CU_OK(cudaMemcpyAsync(d_ctr,iv,16,cudaMemcpyHostToDevice,stream));
                CU_OK(cudaStreamSynchronize(stream));
                CU_OK(cudaEventRecord(begin,stream));
                if(own)
                    guomi::sm4::k_sm4_ctr_0bc<<<grid,512,0,stream>>>(reinterpret_cast<uint4*>(input),reinterpret_cast<uint4*>(output),
                            ctr[0],ctr[1],ctr[2],ctr[3],blocks);
                else syd_launch(input,output,d_rk,d_ctr,blocks,stream);
                CU_OK(cudaEventRecord(end,stream));CU_OK(cudaGetLastError());
                CU_OK(cudaEventSynchronize(end));
                float t=0;CU_OK(cudaEventElapsedTime(&t,begin,end));ms=t;
                CU_OK(cudaMemcpy(dst.data(),output,n,cudaMemcpyDeviceToHost));
                if(!own){
                    CU_OK(cudaMemcpy(check,d_ctr,16,cudaMemcpyDeviceToHost));
                    REQUIRE(!std::memcmp(check,after,16));
                }
            } else {
                auto t0=std::chrono::steady_clock::now();
                if(own){
                    guomi::sm4::Sm4CtrState st{};
                    guomi::sm4::sm4_ctr_init(st,key,iv,guomi::sm4::CtrMode::CTR32);
                    REQUIRE(guomi::sm4::sm4_ctr_crypt_cuda(st,src.data(),dst.data(),n));
                }else REQUIRE(syd_public(src.data(),dst.data(),n,key,iv));
                auto t1=std::chrono::steady_clock::now();
                ms=std::chrono::duration<double,std::milli>(t1-t0).count();
                CU_OK(cudaGetLastError());CU_OK(cudaDeviceSynchronize());
            }
            REQUIRE(ms>0);
            if(std::memcmp(dst.data(),ref.data(),n)!=0) {
                size_t bad=std::mismatch(dst.begin(),dst.end(),ref.begin()).first-dst.begin();
                std::fprintf(stderr,"INVALID %s %s round %d first mismatch byte %zu block %zu expected %02x observed %02x\n",
                        scope_name,name,round,bad,bad/16,ref[bad],dst[bad]);
                return 4;
            }
            if(round>=0) tim[own]+=ms;
            std::printf("%s,%s,%s,%d,%d,%zu,%.9f,%.6f,%zu\n",scope_name,name,round<0?"warmup":"measured",round,pos,n,ms,n*8e-6/ms,n);
            std::fflush(stdout);
        }
        std::fprintf(stderr,"%s verified. sydnash %.6f ms %.3f Gbps, OpenSMX %.6f ms %.3f Gbps, ratio %.4fx\n",
                     scope_name,tim[0]/runs,n*8e-6*runs/tim[0],tim[1]/runs,n*8e-6*runs/tim[1],tim[0]/tim[1]);
    }
    if(resident){
        CU_OK(cudaEventDestroy(begin));CU_OK(cudaEventDestroy(end));CU_OK(cudaStreamDestroy(stream));
        CU_OK(cudaFree(input));CU_OK(cudaFree(output));CU_OK(cudaFree(d_ctr));CU_OK(cudaFree(d_rk));
    }
    std::fputs("All selected SM4-CTR scopes fully verified.\n",stderr);
    return 0;
}
