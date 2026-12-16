# Upstream KUDA (`libkuda`) Attribution

The files in `third_party/kuda/{include,src,LICENSE}` are vendored from the official
EwokOS KUDA project:

- **Repository**: https://github.com/MisaZhu/ewokos.projects (`kuda/libs/kuda/`)
- **Parent OS**: https://github.com/MisaZhu/ewokos
- **Upstream Commit**: `bc843c2`
- **License**: Apache License 2.0 (see `LICENSE`)

## Minimal Local Patch for Blackwell (`sm_100` / `sm_120`, CUDA 13.x cubins)

`src/cubin.c` carries a minimal 4-hunk compatibility patch so `libkuda`'s
machine-independent ELF cubin parser accepts CUDA 13.x `sm_100`/`sm_120` cubins
while remaining 100% compatible with `sm_61..sm_90`:

1. `elf_open`: select `.symtab` by section name so `.nv.merc.symtab` (Mercury
   metadata emitted in CUDA 13+ cubins) does not overwrite the SASS symbol table.
2. `parse_kparam`: validate `((w2 >> 12) & 0x3f) == 0x1f` (CBANK parameter
   space), allowing Blackwell pointer parameters (`Space = 0x5`) and non-zero
   pointee `logAlignment`.
3. `cubin_parse`: skip `.nv.merc.*` Mercury sections in passes 2 and 3.

When targeting external EwokOS boards or custom hardware BSPs, pass
`-DGUOMI_KUDA_EXTERNAL_DIR=/path/to/kuda` and `-DGUOMI_KUDA_BSP_LIB=/path/to/libkudabsp.a`
to CMake to link directly against the platform's own `libkuda.a` and `libkudabsp.a`.
