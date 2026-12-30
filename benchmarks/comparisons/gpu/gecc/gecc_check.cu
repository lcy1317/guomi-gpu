// Standard SM2 digest verification interoperability gate for the upstream CUDA BK3 test.
#include <algorithm>
#include <array>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <limits>
#include <vector>
#include <cmath>
#include <guomi_gpu/sm2.h>
#include "gecc.h"

using namespace gecc;
using namespace gecc::arith;
using namespace gecc::ecdsa;
DEFINE_SM2_FP(Fq_SM2_1, FqSM2, u32, 32, LayoutT<1>, 8, gecc::arith::MONTFLAG::SOS, gecc::arith::CURVEFLAG::SM2);
DEFINE_FP(Fq_SM2_n, FqSM2_n, u32, 32, LayoutT<1>, 8);
DEFINE_EC(G1_1, G1SM2, Fq_SM2_1, SM2_CURVE, 2);
DEFINE_ECDSA(VerifySolver, G1_1_G1SM2, Fq_SM2_1, Fq_SM2_n);

#define CHECK(x) do { if(!(x)) {std::fprintf(stderr,"Check failed at line %d\n",__LINE__);std::exit(2);} } while(0)
#define CUDA(x) do { auto e_=(x); if(e_!=cudaSuccess){std::fprintf(stderr,"CUDA: %s, line %d\n",cudaGetErrorString(e_),__LINE__);std::exit(3);} } while(0)
constexpr u32 unique_items = 1024; // upstream verify_random_init repeats the first 1024
constexpr u32 n = 65536;
constexpr u32 blocks = 128, threads = 256;
using Byte = unsigned char;
struct Record { Byte pk[64], hash[32], sig[64]; };
static_assert(sizeof(Record)==160);
struct UpstreamInput {
  u64 r[unique_items][MAX_LIMBS],s[unique_items][MAX_LIMBS],e[unique_items][MAX_LIMBS],
      x[unique_items][MAX_LIMBS],y[unique_items][MAX_LIMBS];
};
static UpstreamInput g;
void import_be(u64* dest,const Byte* in) {
  std::reverse_copy(in,in+32,reinterpret_cast<Byte*>(dest));
}
static Record records[unique_items];

int main(int argc, char** argv) {
  CHECK(argc==2);
  std::ifstream f(argv[1], std::ios::binary);
  f.read(reinterpret_cast<char*>(records),sizeof(records));
  CHECK(f.good());
  CUDA(cudaSetDevice(0));
  VerifySolver::initialize();
  CUDA(cudaDeviceSynchronize());
  CUDA(cudaGetLastError());
  std::vector<Byte> key(64*n),hash(32*n),signature(64*n),ok(n);
  std::vector<u32> ref(n);
  for(bool mixed:{false,true}) {
    for(u32 i=0; i<n; ++i) {
      const auto &row=records[i%unique_items];
      std::memcpy(key.data()+64*i,row.pk,64);
      std::memcpy(hash.data()+32*i,row.hash,32);
      std::memcpy(signature.data()+64*i,row.sig,64);
      if (mixed && !(i&1)) hash[32*i+31]^=1;
      if(i<unique_items) {
        import_be(g.x[i],row.pk);
        import_be(g.y[i],row.pk+32);
        import_be(g.r[i],row.sig);
        import_be(g.s[i],row.sig+32);
        import_be(g.e[i],hash.data()+32*i);
      }
    }
    std::fill(ok.begin(),ok.end(),0x5a);
    CHECK(guomi::sm2::verify_digests_batch_cuda(key.data(),hash.data(),signature.data(),ok.data(),n));
    CUDA(cudaDeviceSynchronize());
    CUDA(cudaGetLastError());
    for(u32 i=0;i<n;++i) CHECK(ok[i]==unsigned(!mixed||(i&1)));
    std::fprintf(stderr,"OpenSMX PASS n=%u mixed=%d\n",n,int(mixed));
    VerifySolver solver{};
    solver.verify_random_init(g.r,g.s,g.e,g.x,g.y,n);
    CUDA(cudaDeviceSynchronize());
    CUDA(cudaGetLastError());
    CUDA(cudaMemset(solver.results,0xa5,n*sizeof(u32)));
    solver.verify_exec_for_random_input(blocks,threads,true);
    CUDA(cudaDeviceSynchronize());
    CUDA(cudaGetLastError());
    CUDA(cudaMemcpy(ref.data(),solver.results,n*sizeof(u32),cudaMemcpyDeviceToHost));
    CUDA(cudaFree(solver.results)); // upstream's verify_close releases the remaining buffers
    solver.verify_close();
    CUDA(cudaGetLastError());
    u32 failures=0;
    for(u32 i=0;i<n;++i) failures+=ref[i]!=u32(ok[i]);
    std::fprintf(stderr,"gECC BK3 %s n=%u unique=%u mixed=%d compared=%u\n",failures?"MISMATCH":"PASS",n,unique_items,int(mixed),n);
    if(failures) return 4;
  }
  std::fprintf(stderr,"ALL CHECKS PASSED\n");
}
