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

## OpenSMX v15 module limits

The local copies of `src/cubin.h` and `src/internal.h` reserve 512 bytes for
mangled kernel names. In `src/fatbin.c` the aggregate payload limit is
512 MiB for multi-architecture builds. Each native image remains subject to
the 64 MiB limit. These changes are local to the bundled KUDA build.
The [OpenSMX backend](../../src/backends/kuda/README.md) uses the Linux
NVIDIA driver implementation of the BSP.
