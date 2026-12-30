#include <guomi_gpu/sm4.h>
#include <gmssl/sm4.h>
#include <omp.h>
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>
using B=unsigned char;
using Clock=std::chrono::steady_clock;
#define ENSURE(x) do{if(!(x)){fprintf(stderr,"FAIL %d: %s\n",__LINE__,#x);exit(1);}}while(0)

void bench(size_t n,size_t len,int rounds,int parallel,int seed){
    constexpr size_t A=13;
    constexpr int warm=3;
    std::vector<B> keys(n*16),ivs(n*12),aad(n*A),msg(n*len),ct(n*len),tags(n*16);
    std::vector<B> gm_ct(n*len),gm_tags(n*16);
    std::vector<size_t> ao(n),al(n,A),mo(n),ml(n,len);
    std::mt19937 gen(93217+seed);
    for(auto* v:{&keys,&ivs,&aad,&msg})for(auto& x:*v) x=gen()&255;
    for(size_t i=0;i<n;i++){ao[i]=A*i;mo[i]=len*i;}
    int threads=n>1?parallel:1;
    for(int r=-warm;r<rounds;r++){
        for(size_t i=0;i<n;++i){uint32_t nonce=uint32_t(r+warm);std::memcpy(ivs.data()+12*i,&nonce,4);}
        double ms[2]={};
        const int first=(r+warm+seed)&1;
        for(int j=0;j<2;j++) {
            bool cpu=(first^j)!=0;
            if(cpu){
                std::fill(gm_ct.begin(),gm_ct.end(),0x3e);
                std::fill(gm_tags.begin(),gm_tags.end(),0x3e);
            } else {
                std::fill(ct.begin(),ct.end(),0x5e);
                std::fill(tags.begin(),tags.end(),0x5e);
            }
            auto start=Clock::now();
            if(cpu){
                #pragma omp parallel for num_threads(threads) schedule(static) if(threads>1)
                for(size_t i=0;i<n;i++){
                    ENSURE(omp_get_num_threads()==threads);
                    SM4_KEY key;
                    sm4_set_encrypt_key(&key,keys.data()+16*i);
                    ENSURE(sm4_gcm_encrypt(&key,ivs.data()+12*i,12,aad.data()+A*i,A,
                            msg.data()+len*i,len,gm_ct.data()+len*i,16,gm_tags.data()+16*i)==1);
                }
            } else if(n==1){
                ENSURE(guomi::sm4::sm4_gcm_encrypt_cuda(keys.data(),ivs.data(),12,aad.data(),A,
                        msg.data(),ct.data(),len,tags.data(),16));
            } else {
                ENSURE(guomi::sm4::sm4_gcm_encrypt_batch_cuda(keys.data(),ivs.data(),aad.data(),ao.data(),al.data(),
                        msg.data(),ct.data(),mo.data(),ml.data(),tags.data(),16,n));
            }
            ms[cpu]=std::chrono::duration<double,std::milli>(Clock::now()-start).count();
        }
        ENSURE(ct==gm_ct && tags==gm_tags && ms[0]>0 && ms[1]>0);
        if(r>=0)printf("%d,%zu,%zu,%d,%d,%s,%.8f,%.8f,%zu,%zu\n",seed,n,len,threads,r,first?"GmSSL":"OpenSMX",ms[0],ms[1],ct.size(),tags.size());
        fflush(stdout);
    }
}
int main(int argc,char**argv){
    int seed=argc>1?atoi(argv[1]):0,rounds=argc>2?atoi(argv[2]):10;
    omp_set_dynamic(0);
    puts("trial,batch,payload_per_msg,threads,round,first,opensmx_ms,gmssl_ms,checked_bytes,checked_tag_bytes");
    bench(16384,1024,rounds,20,seed);
    bench(1,1u<<20,rounds,1,seed);
    fprintf(stderr,"SM4-GCM PASS: every byte of ciphertext and every 128-bit tag checked.\n");
}
