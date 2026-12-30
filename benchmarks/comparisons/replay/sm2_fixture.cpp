#include <openssl/opensslv.h>
#include <openssl/evp.h>
#include <openssl/core_names.h>
#include <openssl/ec.h>
#include <openssl/bn.h>
#include <openssl/err.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>
#include <cstdint>
#include <set>
#include <array>
#include <algorithm>
#include <fstream>
#define REQUIRE(f) do{if (!(f)){fprintf(stderr,"Fixture failed at %d\n", __LINE__);ERR_print_errors_fp(stderr);abort();}}while(0)
using byte=unsigned char;
struct Rec {byte pub[64], e[32], sig[64];};
static_assert(sizeof(Rec)==160);
int main(int argc,char**argv){
 REQUIRE(argc==3);
 int n=atoi(argv[2]); REQUIRE(n>0 && n<=1048576);
 std::vector<Rec> rows(n);
 #pragma omp parallel for schedule(static)
 for(int i=0;i<n;i++){
   Rec &row=rows[i];
   EVP_PKEY *k=EVP_PKEY_Q_keygen(nullptr,nullptr,"SM2");
   REQUIRE(k && EVP_PKEY_is_a(k,"SM2"));
   byte pub[65]; size_t l=sizeof(pub);
   REQUIRE(EVP_PKEY_get_octet_string_param(k,OSSL_PKEY_PARAM_PUB_KEY,pub,sizeof(pub),&l)==1 && l==65 && pub[0]==4);
   memcpy(row.pub,pub+1,64);
   byte msg[64]={}; snprintf((char*)msg,sizeof(msg),"SM2 digest verification sample %d",i);
   unsigned mdlen=0;
   REQUIRE(EVP_Digest(msg,sizeof(msg),row.e,&mdlen,EVP_sm3(),nullptr)==1 && mdlen==32);
   EVP_PKEY_CTX *ctx=EVP_PKEY_CTX_new(k,nullptr);
   REQUIRE(ctx && EVP_PKEY_sign_init(ctx)==1 && EVP_PKEY_CTX_set_signature_md(ctx,EVP_sm3())==1);
   byte der[100]; size_t dn=sizeof(der);
   REQUIRE(EVP_PKEY_sign(ctx,der,&dn,row.e,32)==1);
   REQUIRE(EVP_PKEY_verify_init(ctx)==1 && EVP_PKEY_CTX_set_signature_md(ctx,EVP_sm3())==1 && EVP_PKEY_verify(ctx,der,dn,row.e,32)==1);
   const byte *src=der;
   ECDSA_SIG *sig=d2i_ECDSA_SIG(nullptr,&src,dn);
   REQUIRE(sig && src==der+dn);
   REQUIRE(BN_bn2binpad(ECDSA_SIG_get0_r(sig),row.sig,32)==32);
   REQUIRE(BN_bn2binpad(ECDSA_SIG_get0_s(sig),row.sig+32,32)==32);
   ECDSA_SIG_free(sig); EVP_PKEY_CTX_free(ctx); EVP_PKEY_free(k);
 }
 std::set<std::array<byte,64>> keys, signatures;
 std::set<std::array<byte,32>> digests;
 for(auto& row:rows){
   std::array<byte,64> tmp; memcpy(tmp.data(),row.pub,64); REQUIRE(keys.insert(tmp).second);
   memcpy(tmp.data(),row.sig,64); REQUIRE(signatures.insert(tmp).second);
   std::array<byte,32> digest; memcpy(digest.data(),row.e,32); REQUIRE(digests.insert(digest).second);
 }
 std::ofstream fd(argv[1],std::ios::binary);
 fd.write(reinterpret_cast<char*>(rows.data()),rows.size()*sizeof(Rec)); fd.close(); REQUIRE(fd);
 printf("Generated %d distinct SM2 keys, digests and signatures, verified all signatures with %s. No secret keys exported.\n",n,OpenSSL_version(OPENSSL_VERSION));
}
