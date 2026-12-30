// Compare device-resident CTR32 only. No authentication or GHASH is timed.
#include <openssl/evp.h>
#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <cstring>
#include <vector>
#include "backends/cuda/sm4/sm4_cuda.cu"
#include "ctr_be.cuh"

#define CHECK(x) do { if (!(x)) { std::fprintf(stderr, "Check failed at %d: %s\n", __LINE__, #x); return 2; } } while (0)
#define CU(x) CHECK((x) == cudaSuccess)
static void be(uint8_t *buf, uint32_t value) {
    for (int j = 3; j >= 0; --j) { buf[j] = uint8_t(value); value >>= 8; }
}

int main(int argc, char **argv) {
    CHECK(argc == 3);
    const int mib = std::atoi(argv[1]), trial = std::atoi(argv[2]);
    CHECK((mib == 64 || mib == 108) && trial >= 1 && trial <= 3);
    const size_t n = size_t(mib) << 20, blocks = n / 16;
    cudaDeviceProp prop{};
    CU(cudaSetDevice(0));
    CU(cudaGetDeviceProperties(&prop, 0));
    const int grid = prop.multiProcessorCount * 12;
    CHECK(blocks % BLOCK_SIZE == 0 && BLOCK_SIZE == 512);
    std::fprintf(stderr, "SM4-CTR32 %s %d MiB trial=%d, OpenSMX grid=%dx512, caixianzhang (BE adapter) grid=%zux512\n",
                 prop.name, mib, trial, grid, blocks / BLOCK_SIZE);

    // Shared public fixture from replay/sm4_pair.cu.
    uint8_t key[] = {0x01,0x23,0x45,0x67,0x89,0xab,0xcd,0xef,0xfe,0xdc,0xba,0x98,0x76,0x54,0x32,0x10};
    uint32_t ctr[] = {0x98761234u,0xCDEFF00Du,0x28374655u,0x17629B42u};
    uint8_t iv[16];
    for (int i = 0; i < 4; ++i) be(iv + 4*i, ctr[i]);
    CHECK(blocks <= UINT32_MAX - ctr[3]);
    std::vector<uint8_t> src(n), dst(n), ref(n+EVP_MAX_BLOCK_LENGTH);
    uint32_t v = 0x85a73192u;
    for (size_t i = 0; i < n; i += 4) {
        v ^= v<<13; v ^= v>>17; v ^= v<<5;
        be(src.data()+i,v);
    }
    int len, tail;
    EVP_CIPHER_CTX *ctx = EVP_CIPHER_CTX_new();
    CHECK(ctx && EVP_EncryptInit_ex(ctx, EVP_sm4_ctr(), nullptr, key, iv) == 1);
    CHECK(EVP_EncryptUpdate(ctx, ref.data(), &len, src.data(), int(n)) == 1);
    CHECK(EVP_EncryptFinal_ex(ctx, ref.data()+len, &tail) == 1 && size_t(len+tail) == n);
    EVP_CIPHER_CTX_free(ctx);
    ref.resize(n);

    uint32_t a[32], b[32];
    guomi::sm4::sm4_set_key_cpu(key, a, false);
    sm4_setkey(b,key);
    CHECK(!std::memcmp(a,b,sizeof(a)));
    guomi::sm4::upload_sm4_tables(a);
    CU(cudaMemcpyToSymbol(constant_iv, iv, 12));
    CU(cudaMemcpyToSymbol(constant_sk, b, sizeof(b)));
    uint32_t *tables[] = {matrix_table_zero, linear_table_zero, matrix_table_one, linear_table_one,
                          matrix_table_two, linear_table_two, matrix_table_three, linear_table_three};
    uint32_t *table[8]{};
    for (int i = 0; i < 8; i++) {
        CU(cudaMalloc(&table[i],128));
        CU(cudaMemcpy(table[i],tables[i],128,cudaMemcpyHostToDevice));
    }
    uint8_t *box, *input, *output;
    CU(cudaMalloc(&box,256));
    CU(cudaMemcpy(box,SboxTable,256,cudaMemcpyHostToDevice));
    CU(cudaMalloc(&input,n));
    CU(cudaMalloc(&output,n));
    CU(cudaMemcpy(input,src.data(),n,cudaMemcpyHostToDevice));
    cudaEvent_t begin, end;
    CU(cudaEventCreate(&begin));
    CU(cudaEventCreate(&end));
    CU(cudaDeviceSynchronize());
    std::puts("mode,impl,phase,round,position,payload_bytes,ms,gbps,verified_bytes");
    for (int r = -4; r < 12; ++r) {
        for (int position = 0; position < 2; ++position) {
            bool own = ((r+4+trial+position)&1);
            CU(cudaMemset(output,0x5a + position,n));
            CU(cudaDeviceSynchronize());
            CU(cudaEventRecord(begin));
            if (own) {
                guomi::sm4::k_sm4_ctr_0bc<<<grid,512>>>(
                    reinterpret_cast<uint4*>(input),reinterpret_cast<uint4*>(output),
                    ctr[0],ctr[1],ctr[2],ctr[3],blocks);
            } else {
                kernal_enc<<<blocks / BLOCK_SIZE,BLOCK_SIZE>>>(box,table[0],table[1],table[2],table[3],
                    table[4],table[5],table[6],table[7],ctr[3],0,input,output);
            }
            CU(cudaEventRecord(end));
            CU(cudaGetLastError());
            CU(cudaEventSynchronize(end));
            float ms = 0;
            CU(cudaEventElapsedTime(&ms,begin,end));
            CU(cudaMemcpy(dst.data(),output,n,cudaMemcpyDeviceToHost));
            CHECK(dst == ref && ms > 0);
            std::printf("resident,%s,%s,%d,%d,%zu,%.9f,%.6f,%zu\n",
                        own ? "opensmx_0bc" : "caixianzhang", r<0 ? "warmup" : "measured",
                        r,position,n,ms,n*8.0e-6/ms,n);
        }
    }
    CU(cudaEventDestroy(begin));
    CU(cudaEventDestroy(end));
    for (auto p : table) CU(cudaFree(p));
    CU(cudaFree(box));
    CU(cudaFree(input));
    CU(cudaFree(output));
    std::fprintf(stderr, "SM4-CTR32 BE adapter PASS: every byte checked against OpenSSL.\n");
}
