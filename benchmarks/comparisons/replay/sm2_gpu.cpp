#include "guomi_gpu/sm2.h"
#include <cuda_runtime.h>
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <vector>
#include <fstream>
#include <iomanip>
#define REQUIRE(f) do{if (!(f)){fprintf(stderr,"OpenSMX check failed at %d\n", __LINE__);std::exit(1);}}while(0)
using byte=uint8_t;
using Clock=std::chrono::steady_clock;
static void run(int n,std::ofstream& out){
 REQUIRE(n>0&&n%2==0&&n<=1048576);
 std::vector<byte> pub(64*n),e(32*n),sig(64*n),ok(n);
 std::ifstream f("ec-valid.bin",std::ios::binary);
 for(int i=0;i<n;i++){
   f.read((char*)(pub.data()+i*64),64);f.read((char*)(e.data()+i*32),32);f.read((char*)(sig.data()+i*64),64);
   REQUIRE(f);
 }
 auto call=[&](bool mixed){
  std::fill(ok.begin(),ok.end(),0xa5);
  REQUIRE(cudaDeviceSynchronize()==cudaSuccess);
  auto start=Clock::now();
  REQUIRE(guomi::sm2::verify_digests_batch_cuda(pub.data(),e.data(),sig.data(),ok.data(),n));
  REQUIRE(cudaDeviceSynchronize()==cudaSuccess);
  auto stop=Clock::now();
  REQUIRE(cudaGetLastError()==cudaSuccess);
  for(int i=0;i<n;i++)REQUIRE(ok[i]==int(!mixed||i%2));
  return std::chrono::duration<double,std::milli>(stop-start).count();
 };
 call(false);
 for(int i=0;i<n;i+=2)e[32*i+31]^=1;
 call(true);
 for(int i=0;i<n;i+=2)e[32*i+31]^=1;
 fprintf(stderr,"OpenSMX checks passed N=%d positive=%d mixed_reject=%d mixed_accept=%d\n",n,n,n/2,n/2);
 for(int i=0;i<3;i++)call(false);
 double sum=0;
 for(int i=1;i<=10;i++){
  auto elapsed=call(false);sum+=elapsed;
  out<<n<<','<<i<<",1,OpenSMX,"<<elapsed<<','<<n*1000/elapsed<<','<<n<<','<<n/2<<'\n';
 }
 out.flush(); REQUIRE(out);
 fprintf(stderr,"PASS N=%d OpenSMX=%.6fms %.0f/s\n",n,sum/10,n*1e4/sum);
}
int main(int argc,char**argv){
 if(argc<3){fprintf(stderr,"usage: gpu-only samples-gpu.csv 256 4096\n");return 2;}
 REQUIRE(cudaSetDevice(0)==cudaSuccess);
 cudaDeviceProp p{};REQUIRE(cudaGetDeviceProperties(&p,0)==cudaSuccess);
 fprintf(stderr,"device=%s SM=%d.%d warmups=3 samples=10\n",p.name,p.major,p.minor);
 std::ofstream out(argv[1]); REQUIRE(out);
 out<<"batch,pair,position,implementation,wall_ms,ops_per_sec,verified_count,untimed_tamper_rejections\n"<<std::setprecision(12);
 for(int i=2;i<argc;i++)run(atoi(argv[i]),out);
 fprintf(stderr,"ALL CHECKS PASSED\n");
}
