#pragma once

#ifdef __cplusplus
extern "C" {
#endif

/* KUDA and the NVIDIA driver define incompatible types with the same names.
 * Keep all KUDA handles opaque at this boundary. The caller serializes calls
 * and owns any borrowed NVIDIA stream. Errors are KUDA result codes. */
int osmx_ku_init(int ordinal, void **native_context);
int osmx_ku_load(const void *image, void **module);
int osmx_ku_function(void *module, const char *name, void **function);
int osmx_ku_set_dynamic_shared(void *function, int bytes);
int osmx_ku_launch(void *function, unsigned gx, unsigned gy, unsigned gz,
                   unsigned bx, unsigned by, unsigned bz, unsigned shared,
                   void *native_stream, void **params);
void *osmx_ku_native_module(void *module);
void *osmx_ku_native_function(void *function);
void osmx_ku_shutdown(void);

#ifdef __cplusplus
}
#endif
