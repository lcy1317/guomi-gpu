#include <openssl/opensslv.h>
#include <openssl/evp.h>
#include <openssl/core_names.h>
#include <openssl/params.h>
#include <openssl/ec.h>
#include <openssl/bn.h>
#include <openssl/err.h>
#include <omp.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>
#include <algorithm>
#include <chrono>
#include <fstream>
#include <iomanip>
#define REQUIRE(f) do{if (!(f)){fprintf(stderr,"CPU check failed at %d\n", __LINE__);ERR_print_errors_fp(stderr);std::exit(1);}}while(0)
using byte=unsigned char;
using Clock=std::chrono::steady_clock;
struct Verify {
 EVP_PKEY_CTX* v=nullptr;
 byte e[32],der[100];
 size_t dn=0;
 void init(std::ifstream& f){
  byte pub[65]={4},sig[64];
  f.read((char*)pub+1,64);f.read((char*)e,32);f.read((char*)sig,64);REQUIRE(f);
  auto* c=EVP_PKEY_CTX_new_from_name(nullptr,"SM2",nullptr);REQUIRE(c&&EVP_PKEY_fromdata_init(c)>0);
  char group[]="SM2";
  OSSL_PARAM a[]={OSSL_PARAM_construct_utf8_string(OSSL_PKEY_PARAM_GROUP_NAME,group,0),
                  OSSL_PARAM_construct_octet_string(OSSL_PKEY_PARAM_PUB_KEY,pub,65),OSSL_PARAM_construct_end()};
  EVP_PKEY* k=nullptr;
  REQUIRE(EVP_PKEY_fromdata(c,&k,EVP_PKEY_PUBLIC_KEY,a)==1);
  REQUIRE(EVP_PKEY_is_a(k,"SM2"));
  EVP_PKEY_CTX_free(c);
  v=EVP_PKEY_CTX_new(k,nullptr);
  EVP_PKEY_free(k); REQUIRE(v && EVP_PKEY_verify_init(v)==1 && EVP_PKEY_CTX_set_signature_md(v,EVP_sm3())==1);
  ECDSA_SIG* t=ECDSA_SIG_new();
  REQUIRE(t && ECDSA_SIG_set0(t,BN_bin2bn(sig,32,nullptr),BN_bin2bn(sig+32,32,nullptr))==1);
  byte *out=der; int len=i2d_ECDSA_SIG(t,&out); REQUIRE(len>0 && len<=int(sizeof(der)));dn=len;
  ECDSA_SIG_free(t);
 }
 ~Verify(){if(v)EVP_PKEY_CTX_free(v);}
};
static void run(int n,std::ofstream& out) {
 REQUIRE(n>0&&n%2==0&&n<=1048576);
 std::vector<Verify> records(n);
 std::vector<int> status(n);
 std::ifstream f("ec-valid.bin",std::ios::binary);
 for(auto& row:records)row.init(f);
 auto call=[&](int threads,bool mixed){
  std::fill(status.begin(),status.end(),-55);
  int actual=0;
  const auto start=Clock::now();
  #pragma omp parallel num_threads(threads) if(threads>1)
  {
   #pragma omp master
   actual=omp_get_num_threads();
   #pragma omp for schedule(static)
   for(int i=0;i<n;i++){
    auto &r=records[i];
    status[i]=EVP_PKEY_verify(r.v,r.der,r.dn,r.e,32);
   }
  }
  auto stop=Clock::now();
  REQUIRE(actual==threads);
  for(int i=0;i<n;i++) REQUIRE(status[i]==int(!mixed||i%2));
  return std::chrono::duration<double,std::milli>(stop-start).count();
 };
 // The two largest batches were measured with the 20-thread baseline only.
 const bool paired=n<8192;
 auto check=[&](bool mixed){
   if (paired) call(1,mixed);
   call(20,mixed);
 };
 check(false);
 for(int i=0;i<n;i+=2)records[i].e[31]^=1;
 check(true);
 for(int i=0;i<n;i+=2)records[i].e[31]^=1;
 fprintf(stderr,"CPU checks passed N=%d valid=%d mixed_reject=%d mixed_accept=%d\n",n,n,n/2,n/2);
 for(int i=0;i<3;i++)check(false);
 for(int pair=0;pair<10;pair++)for(int pos=0;pos<(paired?2:1);pos++){
  int threads=paired && (pair+pos)%2==0 ? 1 : 20;
  double elapsed=call(threads,false);
  out<<n<<','<<pair+1<<','<<pos+1<<",OpenSSL_"<<threads<<"t,"<<elapsed<<','<<n*1e3/elapsed<<','<<n<<','<<n/2<<'\n';
 }
 out.flush();REQUIRE(out);
}
int main(int argc,char**argv){
 if(argc<3){fprintf(stderr,"usage: cpu samples-cpu.csv 256 4096\n");return 2;}
 fprintf(stderr,"%s dynamic=0 warmups=3 samples=10\n",OpenSSL_version(OPENSSL_VERSION));
 omp_set_dynamic(0);
 std::ofstream out(argv[1]);REQUIRE(out);
 out<<"batch,pair,position,implementation,wall_ms,ops_per_sec,verified_count,untimed_tamper_rejections\n"<<std::setprecision(12);
 for(int i=2;i<argc;i++)run(atoi(argv[i]),out);
 fprintf(stderr,"ALL CHECKS PASSED\n");
}
