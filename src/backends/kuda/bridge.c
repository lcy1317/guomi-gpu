/*
 * OpenSMX v15 bridge and Linux NVIDIA Driver API BSP for EwokOS libkuda.
 *
 * Implements the official upstream `struct kuda_backend` (kuda_backend_bsp)
 * contract from MisaZhu/ewokos.projects/kuda over dynamically loaded
 * libcuda.so.1 (ZERO libcudart dependency).
 *
 * Execution path:
 *   guomi-gpu host -> libkuda (handle validation, fatbin/kfatbin/cubin ELF
 *   parsing via cubin.c, parameter window packing via launch.c) ->
 *   nvdriver BSP -> libcuda.so.1 (cuModuleLoadData / cuLaunchKernel with
 *   CU_LAUNCH_PARAM_BUFFER_POINTER consuming libkuda's packed param window).
 */
#define _GNU_SOURCE
#include "bridge.h"
#include "internal.h"
#include "cubin.h"

#include <dlfcn.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

_Static_assert(KUDA_NAME_MAX >= KUBIN_NAME_MAX, "KUDA kernel names must fit without truncation");
_Static_assert(KUDA_MAX_PARAMS >= KUBIN_MAX_PARAMS, "KUDA kernel parameter table is too small");

/* Opaque NVIDIA Driver API handles (kept separate from kuda.h types). */
typedef void *nv_ctx_t;
typedef void *nv_mod_t;
typedef void *nv_func_t;
typedef void *nv_stream_t;
typedef void *nv_event_t;
typedef unsigned long long nv_devptr_t;

struct nv_driver_api {
    void *handle;
    int probed;
    int available;
    int ndev;

    int (*cuInit)(unsigned int);
    int (*cuDeviceGetCount)(int *);
    int (*cuDeviceGet)(int *, int);
    int (*cuDeviceGetName)(char *, int, int);
    int (*cuDeviceGetAttribute)(int *, int, int);
    int (*cuDeviceTotalMem_v2)(size_t *, int);
    int (*cuDevicePrimaryCtxRetain)(nv_ctx_t *, int);
    int (*cuDevicePrimaryCtxRelease_v2)(int);
    int (*cuCtxSetCurrent)(nv_ctx_t);
    int (*cuCtxSynchronize)(void);
    int (*cuModuleLoadData)(nv_mod_t *, const void *);
    int (*cuModuleUnload)(nv_mod_t);
    int (*cuModuleGetFunction)(nv_func_t *, nv_mod_t, const char *);
    int (*cuFuncSetAttribute)(nv_func_t, int, int);
    int (*cuMemAlloc_v2)(nv_devptr_t *, size_t);
    int (*cuMemFree_v2)(nv_devptr_t);
    int (*cuMemGetInfo_v2)(size_t *, size_t *);
    int (*cuMemcpyHtoD_v2)(nv_devptr_t, const void *, size_t);
    int (*cuMemcpyDtoH_v2)(void *, nv_devptr_t, size_t);
    int (*cuMemcpyDtoD_v2)(nv_devptr_t, nv_devptr_t, size_t);
    int (*cuMemsetD8_v2)(nv_devptr_t, unsigned char, size_t);
    int (*cuMemsetD32_v2)(nv_devptr_t, unsigned int, size_t);
    int (*cuLaunchKernel)(nv_func_t,
                          unsigned int, unsigned int, unsigned int,
                          unsigned int, unsigned int, unsigned int,
                          unsigned int, nv_stream_t, void **, void **);
    int (*cuStreamCreate)(nv_stream_t *, unsigned int);
    int (*cuStreamDestroy_v2)(nv_stream_t);
    int (*cuStreamSynchronize)(nv_stream_t);
    int (*cuStreamQuery)(nv_stream_t);
    int (*cuStreamWaitEvent)(nv_stream_t, nv_event_t, unsigned int);
    int (*cuEventCreate)(nv_event_t *, unsigned int);
    int (*cuEventDestroy_v2)(nv_event_t);
    int (*cuEventRecord)(nv_event_t, nv_stream_t);
    int (*cuEventSynchronize)(nv_event_t);
    int (*cuEventQuery)(nv_event_t);
    int (*cuEventElapsedTime)(float *, nv_event_t, nv_event_t);
};

static struct nv_driver_api g_nv;

static CUresult map_nv_err(int rc)
{
    switch (rc) {
    case 0:   return KUDA_SUCCESS;
    case 1:   return KUDA_ERROR_INVALID_VALUE;
    case 2:   return KUDA_ERROR_OUT_OF_MEMORY;
    case 3:   return KUDA_ERROR_NOT_INITIALIZED;
    case 4:   return KUDA_ERROR_DEINITIALIZED;
    case 100: return KUDA_ERROR_NO_DEVICE;
    case 101: return KUDA_ERROR_INVALID_DEVICE;
    case 200: return KUDA_ERROR_INVALID_IMAGE;
    case 201: return KUDA_ERROR_INVALID_CONTEXT;
    case 209: return KUDA_ERROR_NO_BINARY_FOR_GPU;
    case 218: return KUDA_ERROR_INVALID_PTX;
    case 300: return KUDA_ERROR_INVALID_SOURCE;
    case 301: return KUDA_ERROR_FILE_NOT_FOUND;
    case 400: return KUDA_ERROR_INVALID_HANDLE;
    case 500: return KUDA_ERROR_NOT_FOUND;
    case 600: return KUDA_ERROR_NOT_READY;
    case 701: return KUDA_ERROR_LAUNCH_OUT_OF_RESOURCES;
    case 709: return KUDA_ERROR_CONTEXT_IS_DESTROYED;
    case 719: return KUDA_ERROR_LAUNCH_FAILED;
    case 801: return KUDA_ERROR_NOT_SUPPORTED;
    default:  return KUDA_ERROR_UNKNOWN;
    }
}

#define LOAD_SYM(field, symname) do { \
    *(void **)(&g_nv.field) = dlsym(g_nv.handle, symname); \
    if (!g_nv.field) return 0; \
} while (0)

static int nv_load_driver(void)
{
    if (g_nv.probed)
        return g_nv.available ? g_nv.ndev : 0;
    g_nv.probed = 1;
    g_nv.available = 0;
    g_nv.ndev = 0;

    g_nv.handle = dlopen("libcuda.so.1", RTLD_LAZY | RTLD_LOCAL);
    if (!g_nv.handle)
        g_nv.handle = dlopen("libcuda.so", RTLD_LAZY | RTLD_LOCAL);
    if (!g_nv.handle)
        return 0;

    LOAD_SYM(cuInit,                     "cuInit");
    LOAD_SYM(cuDeviceGetCount,           "cuDeviceGetCount");
    LOAD_SYM(cuDeviceGet,                "cuDeviceGet");
    LOAD_SYM(cuDeviceGetName,            "cuDeviceGetName");
    LOAD_SYM(cuDeviceGetAttribute,       "cuDeviceGetAttribute");
    LOAD_SYM(cuDeviceTotalMem_v2,        "cuDeviceTotalMem_v2");
    LOAD_SYM(cuDevicePrimaryCtxRetain,   "cuDevicePrimaryCtxRetain");
    LOAD_SYM(cuDevicePrimaryCtxRelease_v2, "cuDevicePrimaryCtxRelease_v2");
    LOAD_SYM(cuCtxSetCurrent,            "cuCtxSetCurrent");
    LOAD_SYM(cuCtxSynchronize,           "cuCtxSynchronize");
    LOAD_SYM(cuModuleLoadData,           "cuModuleLoadData");
    LOAD_SYM(cuModuleUnload,             "cuModuleUnload");
    LOAD_SYM(cuModuleGetFunction,        "cuModuleGetFunction");
    LOAD_SYM(cuFuncSetAttribute,         "cuFuncSetAttribute");
    LOAD_SYM(cuMemAlloc_v2,              "cuMemAlloc_v2");
    LOAD_SYM(cuMemFree_v2,               "cuMemFree_v2");
    LOAD_SYM(cuMemGetInfo_v2,            "cuMemGetInfo_v2");
    LOAD_SYM(cuMemcpyHtoD_v2,            "cuMemcpyHtoD_v2");
    LOAD_SYM(cuMemcpyDtoH_v2,            "cuMemcpyDtoH_v2");
    LOAD_SYM(cuMemcpyDtoD_v2,            "cuMemcpyDtoD_v2");
    LOAD_SYM(cuMemsetD8_v2,              "cuMemsetD8_v2");
    LOAD_SYM(cuMemsetD32_v2,             "cuMemsetD32_v2");
    LOAD_SYM(cuLaunchKernel,             "cuLaunchKernel");
    LOAD_SYM(cuStreamCreate,             "cuStreamCreate");
    LOAD_SYM(cuStreamDestroy_v2,         "cuStreamDestroy_v2");
    LOAD_SYM(cuStreamSynchronize,        "cuStreamSynchronize");
    LOAD_SYM(cuStreamQuery,              "cuStreamQuery");
    LOAD_SYM(cuStreamWaitEvent,          "cuStreamWaitEvent");
    LOAD_SYM(cuEventCreate,              "cuEventCreate");
    LOAD_SYM(cuEventDestroy_v2,          "cuEventDestroy_v2");
    LOAD_SYM(cuEventRecord,              "cuEventRecord");
    LOAD_SYM(cuEventSynchronize,         "cuEventSynchronize");
    LOAD_SYM(cuEventQuery,               "cuEventQuery");
    LOAD_SYM(cuEventElapsedTime,         "cuEventElapsedTime");

    if (g_nv.cuInit(0) != 0)
        return 0;
    int count = 0;
    if (g_nv.cuDeviceGetCount(&count) != 0 || count <= 0)
        return 0;

    g_nv.available = 1;
    g_nv.ndev = count;
    return count;
}

struct nv_ctx_state {
    int nv_dev;
    nv_ctx_t drv_ctx;
    nv_devptr_t *allocs;
    size_t nallocs;
    size_t cap_allocs;
};

struct nv_mod_state {
    nv_mod_t drv_mod;
    nv_func_t drv_funcs[KUDA_MAX_KERNELS];
    int dyn_smem_applied[KUDA_MAX_KERNELS];
};

static int nv_ensure_ctx(CUcontext ctx)
{
    struct nv_ctx_state *cs = (struct nv_ctx_state *)ctx->be_priv;
    if (!cs || !cs->drv_ctx)
        return 201;
    return g_nv.cuCtxSetCurrent(cs->drv_ctx);
}

static int nv_probe(void)
{
    return nv_load_driver();
}

static CUresult nv_device_name(CUdevice dev, char *name, int len)
{
    int nv_dev = 0;
    int rc = g_nv.cuDeviceGet(&nv_dev, (int)dev);
    if (rc != 0)
        return map_nv_err(rc);
    return map_nv_err(g_nv.cuDeviceGetName(name, len, nv_dev));
}

static CUresult nv_device_attr(CUdevice dev, CUdevice_attribute attrib, int *pi)
{
    int nv_dev = 0;
    int rc = g_nv.cuDeviceGet(&nv_dev, (int)dev);
    if (rc != 0)
        return map_nv_err(rc);
    return map_nv_err(g_nv.cuDeviceGetAttribute(pi, (int)attrib, nv_dev));
}

static CUresult nv_device_total_mem(CUdevice dev, size_t *bytes)
{
    int nv_dev = 0;
    int rc = g_nv.cuDeviceGet(&nv_dev, (int)dev);
    if (rc != 0)
        return map_nv_err(rc);
    return map_nv_err(g_nv.cuDeviceTotalMem_v2(bytes, nv_dev));
}

static CUresult nv_ctx_create(CUcontext ctx)
{
    struct nv_ctx_state *cs = (struct nv_ctx_state *)calloc(1, sizeof(*cs));
    if (!cs)
        return KUDA_ERROR_OUT_OF_MEMORY;
    int rc = g_nv.cuDeviceGet(&cs->nv_dev, (int)ctx->dev);
    if (rc != 0) {
        free(cs);
        return map_nv_err(rc);
    }
    rc = g_nv.cuDevicePrimaryCtxRetain(&cs->drv_ctx, cs->nv_dev);
    if (rc != 0) {
        free(cs);
        return map_nv_err(rc);
    }
    /* ScopedContext binds the retained primary context around each use. */
    ctx->be_priv = cs;
    return KUDA_SUCCESS;
}

static CUresult nv_ctx_destroy(CUcontext ctx)
{
    struct nv_ctx_state *cs = (struct nv_ctx_state *)ctx->be_priv;
    if (!cs)
        return KUDA_SUCCESS;
    (void)g_nv.cuCtxSetCurrent(cs->drv_ctx);
    for (size_t i = 0; i < cs->nallocs; i++) {
        if (cs->allocs[i])
            (void)g_nv.cuMemFree_v2(cs->allocs[i]);
    }
    free(cs->allocs);
    (void)g_nv.cuDevicePrimaryCtxRelease_v2(cs->nv_dev);
    free(cs);
    ctx->be_priv = NULL;
    return KUDA_SUCCESS;
}

static CUresult nv_ctx_sync(CUcontext ctx)
{
    int rc = nv_ensure_ctx(ctx);
    if (rc != 0)
        return map_nv_err(rc);
    return map_nv_err(g_nv.cuCtxSynchronize());
}

static CUresult nv_module_load_image(CUmodule mod, const void *image, size_t size_hint)
{
    int rc = nv_ensure_ctx(mod->ctx);
    if (rc != 0)
        return map_nv_err(rc);

    size_t size = cubin_image_size(image, size_hint);
    if (size == 0)
        return KUDA_ERROR_INVALID_IMAGE;

    uint8_t *copy = (uint8_t *)malloc(size);
    if (!copy)
        return KUDA_ERROR_OUT_OF_MEMORY;
    memcpy(copy, image, size);

    struct cubin_image *img = (struct cubin_image *)calloc(1, sizeof(*img));
    if (!img) {
        free(copy);
        return KUDA_ERROR_OUT_OF_MEMORY;
    }
    int prc = cubin_parse(img, copy, size);
    if (prc != KUBIN_OK || img->nkernels <= 0 || img->nkernels > KUDA_MAX_KERNELS) {
        free(img);
        free(copy);
        return prc == KUBIN_ERR_RESOURCES ? KUDA_ERROR_OUT_OF_MEMORY : KUDA_ERROR_INVALID_IMAGE;
    }

    struct nv_mod_state *ms = (struct nv_mod_state *)calloc(1, sizeof(*ms));
    if (!ms) {
        free(img);
        free(copy);
        return KUDA_ERROR_OUT_OF_MEMORY;
    }

    rc = g_nv.cuModuleLoadData(&ms->drv_mod, copy);
    if (rc != 0) {
        free(ms);
        free(img);
        free(copy);
        return map_nv_err(rc);
    }

    mod->image_copy = copy;
    mod->image_size = size;
    mod->arch = img->sm;
    mod->nkernels = img->nkernels;
    for (int i = 0; i < img->nkernels; i++) {
        const struct cubin_kernel *k = &img->kernels[i];
        struct kuda_kernel_info *ki = &mod->kernels[i];
        memcpy(ki->name, k->name, strlen(k->name) + 1);
        ki->nparams = k->nparams;
        for (unsigned p = 0; p < k->nparams; p++) {
            ki->params[p].ordinal = k->params[p].ordinal;
            ki->params[p].offset  = k->params[p].offset;
            ki->params[p].size    = k->params[p].size;
        }
        ki->param_base  = k->param_base;
        ki->param_total = k->param_total;
        ki->shared_size = k->shared_size;
        ki->frame_size  = k->frame_size;
        ki->reg_count   = k->reg_count;
        ki->cbank0_size = k->cbank[0].size;

        int frc = g_nv.cuModuleGetFunction(&ms->drv_funcs[i], ms->drv_mod, ki->name);
        if (frc != 0) {
            (void)g_nv.cuModuleUnload(ms->drv_mod);
            free(ms);
            free(img);
            /* mod->image_copy freed by module.c on error */
            return map_nv_err(frc);
        }
    }

    free(img);
    mod->be_priv = ms;
    return KUDA_SUCCESS;
}

static CUresult nv_module_load(CUmodule mod)
{
    (void)mod;
    return KUDA_ERROR_NOT_SUPPORTED;
}

static CUresult nv_module_unload(CUmodule mod)
{
    struct nv_mod_state *ms = (struct nv_mod_state *)mod->be_priv;
    if (!ms)
        return KUDA_SUCCESS;
    (void)nv_ensure_ctx(mod->ctx);
    if (ms->drv_mod)
        (void)g_nv.cuModuleUnload(ms->drv_mod);
    free(ms);
    mod->be_priv = NULL;
    return KUDA_SUCCESS;
}

static CUresult nv_mem_alloc(CUcontext ctx, CUdeviceptr *dptr, size_t bytes)
{
    int rc = nv_ensure_ctx(ctx);
    if (rc != 0)
        return map_nv_err(rc);
    struct nv_ctx_state *cs = (struct nv_ctx_state *)ctx->be_priv;
    nv_devptr_t ptr = 0;
    rc = g_nv.cuMemAlloc_v2(&ptr, bytes);
    if (rc != 0)
        return map_nv_err(rc);
    if (cs->nallocs == cs->cap_allocs) {
        size_t ncap = cs->cap_allocs ? cs->cap_allocs * 2 : 64;
        nv_devptr_t *na = (nv_devptr_t *)realloc(cs->allocs, ncap * sizeof(*na));
        if (!na) {
            (void)g_nv.cuMemFree_v2(ptr);
            return KUDA_ERROR_OUT_OF_MEMORY;
        }
        cs->allocs = na;
        cs->cap_allocs = ncap;
    }
    cs->allocs[cs->nallocs++] = ptr;
    *dptr = (CUdeviceptr)ptr;
    return KUDA_SUCCESS;
}

static CUresult nv_mem_free(CUcontext ctx, CUdeviceptr dptr)
{
    int rc = nv_ensure_ctx(ctx);
    if (rc != 0)
        return map_nv_err(rc);
    struct nv_ctx_state *cs = (struct nv_ctx_state *)ctx->be_priv;
    for (size_t i = 0; i < cs->nallocs; i++) {
        if (cs->allocs[i] == (nv_devptr_t)dptr) {
            cs->allocs[i] = cs->allocs[--cs->nallocs];
            return map_nv_err(g_nv.cuMemFree_v2((nv_devptr_t)dptr));
        }
    }
    return KUDA_ERROR_INVALID_VALUE;
}

static CUresult nv_mem_info(CUcontext ctx, size_t *free_b, size_t *total_b)
{
    int rc = nv_ensure_ctx(ctx);
    if (rc != 0)
        return map_nv_err(rc);
    return map_nv_err(g_nv.cuMemGetInfo_v2(free_b, total_b));
}

static CUresult nv_memcpy_h2d(CUcontext ctx, CUdeviceptr dst, const void *src, size_t n)
{
    int rc = nv_ensure_ctx(ctx);
    if (rc != 0)
        return map_nv_err(rc);
    return map_nv_err(g_nv.cuMemcpyHtoD_v2((nv_devptr_t)dst, src, n));
}

static CUresult nv_memcpy_d2h(CUcontext ctx, void *dst, CUdeviceptr src, size_t n)
{
    int rc = nv_ensure_ctx(ctx);
    if (rc != 0)
        return map_nv_err(rc);
    return map_nv_err(g_nv.cuMemcpyDtoH_v2(dst, (nv_devptr_t)src, n));
}

static CUresult nv_memcpy_d2d(CUcontext ctx, CUdeviceptr dst, CUdeviceptr src, size_t n)
{
    int rc = nv_ensure_ctx(ctx);
    if (rc != 0)
        return map_nv_err(rc);
    return map_nv_err(g_nv.cuMemcpyDtoD_v2((nv_devptr_t)dst, (nv_devptr_t)src, n));
}

static CUresult nv_memset_d8(CUcontext ctx, CUdeviceptr dst, unsigned char v, size_t n)
{
    int rc = nv_ensure_ctx(ctx);
    if (rc != 0)
        return map_nv_err(rc);
    return map_nv_err(g_nv.cuMemsetD8_v2((nv_devptr_t)dst, v, n));
}

static CUresult nv_memset_d32(CUcontext ctx, CUdeviceptr dst, unsigned int v, size_t n)
{
    int rc = nv_ensure_ctx(ctx);
    if (rc != 0)
        return map_nv_err(rc);
    return map_nv_err(g_nv.cuMemsetD32_v2((nv_devptr_t)dst, v, n));
}

static CUresult nv_launch_one(CUcontext ctx, CUfunction f, const struct kuda_launch_cfg *cfg)
{
    struct nv_mod_state *ms = (struct nv_mod_state *)f->mod->be_priv;
    if (!ms)
        return KUDA_ERROR_INVALID_HANDLE;
    if (f->be_id < 0)
        f->be_id = (int)(f->kernel - f->mod->kernels);
    if (f->be_id < 0 || f->be_id >= f->mod->nkernels)
        return KUDA_ERROR_INVALID_HANDLE;

    nv_func_t drv_fn = ms->drv_funcs[f->be_id];
    unsigned dyn_smem = (cfg->smem > f->kernel->shared_size)
                        ? (cfg->smem - f->kernel->shared_size) : 0u;
    if (f->dyn_smem_set && ms->dyn_smem_applied[f->be_id] != (int)f->max_dyn_smem) {
        int rc = g_nv.cuFuncSetAttribute(
            drv_fn, (int)KU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES,
            (int)f->max_dyn_smem);
        if (rc != 0)
            return map_nv_err(rc);
        ms->dyn_smem_applied[f->be_id] = (int)f->max_dyn_smem;
    }

    nv_stream_t drv_stream = cfg->stream ? (nv_stream_t)cfg->stream->be_priv : NULL;
    size_t psize = cfg->params_size;
    void *extra_buf[5] = {
        KU_LAUNCH_PARAM_BUFFER_POINTER, (void *)cfg->params,
        KU_LAUNCH_PARAM_BUFFER_SIZE,    &psize,
        KU_LAUNCH_PARAM_END
    };
    void **extra = (psize > 0 && cfg->params) ? extra_buf : NULL;
    (void)ctx;
    int rc = g_nv.cuLaunchKernel(
        drv_fn,
        cfg->grid[0],  cfg->grid[1],  cfg->grid[2],
        cfg->block[0], cfg->block[1], cfg->block[2],
        dyn_smem, drv_stream, NULL, extra);
    return map_nv_err(rc);
}

static CUresult nv_launch(CUcontext ctx, CUfunction f, const struct kuda_launch_cfg *cfg)
{
    int rc = nv_ensure_ctx(ctx);
    if (rc != 0)
        return map_nv_err(rc);
    return nv_launch_one(ctx, f, cfg);
}

static CUresult nv_stream_create(CUstream s)
{
    int rc = nv_ensure_ctx(s->ctx);
    if (rc != 0)
        return map_nv_err(rc);
    nv_stream_t st = NULL;
    rc = g_nv.cuStreamCreate(&st, s->flags);
    if (rc != 0)
        return map_nv_err(rc);
    s->be_priv = st;
    return KUDA_SUCCESS;
}

static CUresult nv_stream_destroy(CUstream s)
{
    if (!s->be_priv)
        return KUDA_SUCCESS;
    (void)nv_ensure_ctx(s->ctx);
    int rc = g_nv.cuStreamDestroy_v2((nv_stream_t)s->be_priv);
    s->be_priv = NULL;
    return map_nv_err(rc);
}

static CUresult nv_stream_sync(CUcontext ctx, CUstream s)
{
    int rc = nv_ensure_ctx(ctx);
    if (rc != 0)
        return map_nv_err(rc);
    return map_nv_err(g_nv.cuStreamSynchronize(s ? (nv_stream_t)s->be_priv : NULL));
}

static CUresult nv_stream_query(CUcontext ctx, CUstream s)
{
    int rc = nv_ensure_ctx(ctx);
    if (rc != 0)
        return map_nv_err(rc);
    return map_nv_err(g_nv.cuStreamQuery(s ? (nv_stream_t)s->be_priv : NULL));
}

static CUresult nv_stream_wait_event(CUcontext ctx, CUstream s, CUevent ev, unsigned flags)
{
    int rc = nv_ensure_ctx(ctx);
    if (rc != 0)
        return map_nv_err(rc);
    return map_nv_err(g_nv.cuStreamWaitEvent(
        s ? (nv_stream_t)s->be_priv : NULL, (nv_event_t)ev->be_priv, flags));
}

static CUresult nv_event_create(CUevent ev)
{
    int rc = nv_ensure_ctx(ev->ctx);
    if (rc != 0)
        return map_nv_err(rc);
    nv_event_t e = NULL;
    rc = g_nv.cuEventCreate(&e, ev->flags);
    if (rc != 0)
        return map_nv_err(rc);
    ev->be_priv = e;
    return KUDA_SUCCESS;
}

static CUresult nv_event_destroy(CUevent ev)
{
    if (!ev->be_priv)
        return KUDA_SUCCESS;
    (void)nv_ensure_ctx(ev->ctx);
    int rc = g_nv.cuEventDestroy_v2((nv_event_t)ev->be_priv);
    ev->be_priv = NULL;
    return map_nv_err(rc);
}

static CUresult nv_event_record(CUevent ev, CUstream s)
{
    int rc = nv_ensure_ctx(ev->ctx);
    if (rc != 0)
        return map_nv_err(rc);
    return map_nv_err(g_nv.cuEventRecord(
        (nv_event_t)ev->be_priv, s ? (nv_stream_t)s->be_priv : NULL));
}

static CUresult nv_event_sync(CUevent ev)
{
    int rc = nv_ensure_ctx(ev->ctx);
    if (rc != 0)
        return map_nv_err(rc);
    return map_nv_err(g_nv.cuEventSynchronize((nv_event_t)ev->be_priv));
}

static CUresult nv_event_query(CUevent ev)
{
    int rc = nv_ensure_ctx(ev->ctx);
    if (rc != 0)
        return map_nv_err(rc);
    return map_nv_err(g_nv.cuEventQuery((nv_event_t)ev->be_priv));
}

static CUresult nv_event_elapsed(CUevent start, CUevent end, float *ms)
{
    int rc = nv_ensure_ctx(start->ctx);
    if (rc != 0)
        return map_nv_err(rc);
    return map_nv_err(g_nv.cuEventElapsedTime(
        ms, (nv_event_t)start->be_priv, (nv_event_t)end->be_priv));
}

static CUresult nv_graph_instantiate(CUcontext ctx, struct CUgraphExec_st *exec,
                                     const struct kuda_launch_cfg *launches, size_t n)
{
    (void)ctx; (void)launches; (void)n;
    exec->be_priv = NULL;
    return KUDA_SUCCESS;
}

static CUresult nv_graph_exec(CUcontext ctx, struct CUgraphExec_st *exec,
                              const struct kuda_launch_cfg *launches, size_t n)
{
    (void)exec;
    int rc = nv_ensure_ctx(ctx);
    if (rc != 0)
        return map_nv_err(rc);
    for (size_t i = 0; i < n; i++) {
        CUresult r = nv_launch_one(ctx, launches[i].func, &launches[i]);
        if (r != KUDA_SUCCESS)
            return r;
    }
    return map_nv_err(g_nv.cuStreamSynchronize(
        (n > 0 && launches[0].stream) ? (nv_stream_t)launches[0].stream->be_priv : NULL));
}

static void nv_graph_exec_destroy(CUcontext ctx, struct CUgraphExec_st *exec)
{
    (void)ctx; (void)exec;
}

static const struct kuda_backend k_nvdriver_backend = {
    .name               = "nvdriver",
    .image_arch         = 0, /* dynamically derived from device compute capability */
    .probe              = nv_probe,
    .device_name        = nv_device_name,
    .device_attr        = nv_device_attr,
    .device_total_mem   = nv_device_total_mem,
    .ctx_create         = nv_ctx_create,
    .ctx_destroy        = nv_ctx_destroy,
    .ctx_sync           = nv_ctx_sync,
    .module_load_image  = nv_module_load_image,
    .module_load        = nv_module_load,
    .module_unload      = nv_module_unload,
    .mem_alloc          = nv_mem_alloc,
    .mem_free           = nv_mem_free,
    .mem_info           = nv_mem_info,
    .memcpy_h2d         = nv_memcpy_h2d,
    .memcpy_d2h         = nv_memcpy_d2h,
    .memcpy_d2d         = nv_memcpy_d2d,
    .memset_d8          = nv_memset_d8,
    .memset_d32         = nv_memset_d32,
    .launch             = nv_launch,
    .stream_create      = nv_stream_create,
    .stream_destroy     = nv_stream_destroy,
    .stream_sync        = nv_stream_sync,
    .stream_query       = nv_stream_query,
    .stream_wait_event  = nv_stream_wait_event,
    .event_create       = nv_event_create,
    .event_destroy      = nv_event_destroy,
    .event_record       = nv_event_record,
    .event_sync         = nv_event_sync,
    .event_query        = nv_event_query,
    .event_elapsed      = nv_event_elapsed,
    .graph_instantiate  = nv_graph_instantiate,
    .graph_exec         = nv_graph_exec,
    .graph_exec_destroy = nv_graph_exec_destroy,
};

/* Strong override of libkuda's weak bsp_default.c hook. */
const struct kuda_backend *kuda_backend_bsp(void)
{
    return nv_load_driver() > 0 ? &k_nvdriver_backend : NULL;
}

static CUcontext context;

int osmx_ku_init(int ordinal, void **native_context)
{
    if (!native_context)
        return KUDA_ERROR_INVALID_VALUE;
    *native_context = NULL;
    CUresult result = kuInit(0);
    if (result != KUDA_SUCCESS)
        return result;
    /* kuInit can succeed on a CPU simulator. Only this BSP owns a retained
     * NVIDIA primary context for the native streams used by v15. */
    if (kuda_be != &k_nvdriver_backend)
        return KUDA_ERROR_NO_DEVICE;
    CUdevice device;
    result = kuDeviceGet(&device, ordinal);
    if (result != KUDA_SUCCESS)
        return result;
    if (context) {
        if (context->dev != device)
            return KUDA_ERROR_INVALID_DEVICE;
        result = kuCtxSetCurrent(context);
    } else {
        result = kuCtxCreate(&context, 0, device);
    }
    if (result == KUDA_SUCCESS)
        *native_context = ((struct nv_ctx_state *)context->be_priv)->drv_ctx;
    return result;
}

void osmx_ku_shutdown(void)
{
    if (context) {
        /* Context destruction also unloads all its modules and functions. */
        (void)kuCtxDestroy(context);
        context = NULL;
    }
    if (g_nv.handle) {
        dlclose(g_nv.handle);
        g_nv.handle = NULL;
    }
}

int osmx_ku_load(const void *image, void **module)
{
    if (!module || !image)
        return KUDA_ERROR_INVALID_VALUE;
    *module = NULL;
    if (!context || kuda_ctx_current != context)
        return KUDA_ERROR_INVALID_CONTEXT;
    CUmodule loaded = NULL;
    CUresult result = kuModuleLoadData(&loaded, image);
    if (result == KUDA_SUCCESS)
        *module = loaded;
    return result;
}

int osmx_ku_function(void *module, const char *name, void **function)
{
    if (!function)
        return KUDA_ERROR_INVALID_VALUE;
    *function = NULL;
    CUfunction resolved = NULL;
    CUresult result = kuModuleGetFunction(&resolved, module, name);
    if (result == KUDA_SUCCESS)
        *function = resolved;
    return result;
}

int osmx_ku_set_dynamic_shared(void *function, int bytes)
{
    return kuFuncSetAttribute(function, KU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES, bytes);
}

void *osmx_ku_native_module(void *module)
{
    CUmodule mod = module;
    if (!kuda_mod_live(mod) || mod->ctx != context)
        return NULL;
    return ((struct nv_mod_state *)mod->be_priv)->drv_mod;
}

void *osmx_ku_native_function(void *function)
{
    CUfunction fn = function;
    if (!kuda_func_live(fn) || fn->mod->ctx != context)
        return NULL;
    /* be_id remains -1 until the first launch. Attributes are set earlier. */
    const struct nv_mod_state *state = fn->mod->be_priv;
    return state->drv_funcs[fn->kernel - fn->mod->kernels];
}

int osmx_ku_launch(void *function, unsigned gx, unsigned gy, unsigned gz,
                   unsigned bx, unsigned by, unsigned bz, unsigned shared,
                   void *native_stream, void **params)
{
    if (!context || kuda_ctx_current != context)
        return KUDA_ERROR_INVALID_CONTEXT;
    /* libkuda validates stream ownership and the BSP unwraps be_priv at
     * submission. Borrow the driver's stream strictly for this call, leaving
     * creation, synchronization and destruction to the workspace owner. */
    struct CUstream_st borrowed = {
        .ctx = context, .be_priv = native_stream, .next = context->streams
    };
    if (native_stream)
        context->streams = &borrowed;
    CUresult result = kuLaunchKernel(function, gx, gy, gz, bx, by, bz, shared,
                                    native_stream ? &borrowed : NULL, params, NULL);
    context->streams = borrowed.next;
    return result;
}
