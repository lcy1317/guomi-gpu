#include "sm4_cuda.cu"

// Keep the upstream launch geometry. Retain the original counter writeback.
void syd_launch(uint8_t *src, uint8_t *dst, uint32_t *d_rk, uint8_t *d_ctr,
                size_t blocks, cudaStream_t stream) {
    sm4_encrypt_cuda_ctr<<<(blocks+1023)/1024,1024,0,stream>>>(src,dst,d_rk,blocks,d_ctr);
}
int syd_kernel_regs() {
    cudaFuncAttributes a{};
    if(cudaFuncGetAttributes(&a,sm4_encrypt_cuda_ctr)!=cudaSuccess) return -1;
    return a.numRegs;
}
void syd_expand(uint32_t *rk, const uint8_t *key) {
    sm4_key_t k{};
    sm4_cuda_set_encrypt_key(&k,key);
    memcpy(rk,k.rk,sizeof(k.rk));
}
bool syd_public(const uint8_t *in, uint8_t *out, size_t bytes,
                const uint8_t *key, const uint8_t *iv) {
    sm4_ctr_ctx_t ctx{};
    size_t n=0, tail=0;
    if(sm4_ctr32_cuda_encrypt_init(&ctx,key,iv,0,bytes/16)!=0) return false;
    int u=sm4_ctr32_cuda_encrypt_update(&ctx,in,bytes,out,&n);
    int f=sm4_ctr32_cuda_encrypt_finish(&ctx,out+bytes,&tail);
    // The upstream finish releases device buffers but leaves its created stream alive.
    return cudaStreamDestroy(ctx.stream)==cudaSuccess && !u && !f && n==bytes && !tail;
}
