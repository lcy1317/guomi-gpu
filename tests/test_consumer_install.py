#!/usr/bin/env python3
"""
End-to-end out-of-tree install, header-linkage & consumer verification for OpenSMX v15.0.

Verifies:
  1. SM3-only install + find_package(OpenSMX 15.0 REQUIRED COMPONENTS sm3)
     + full installed sm3.h declaration linkage probe (0 undefined symbols)
     + nm symbol audit proving ZERO SM2/SM4/SM9/benchmark symbols
     + negative check rejecting missing COMPONENTS sm9.
  2. Full install + full installed-header linkage probe across ALL 4 algorithm headers
     (sm2.h, sm3.h, sm4.h, sm9.h -> all non-inline runtime functions link cleanly).
  3. Exact C99 ABI symbol export audit on libopensmx_c.so matching EVERY opensmx_*
     declaration in installed opensmx_c.h (exact set match, 0 leaked C++ symbols).
  4. Pure C99 consumer (-std=c99 -Wall -Wextra -Werror) via find_package(COMPONENTS c_api)
     and via pkg-config opensmx-c.
  5. Full C++17 consumer via find_package(OpenSMX) AND direct pkg-config --cflags --libs opensmx
     (without requiring --static).
"""
import argparse
import os
import re
import shutil
import subprocess
import sys
import tempfile


def run(cmd, cwd=None, env=None, expect_fail=False, quiet=False):
    print("  $", " ".join(cmd))
    res = subprocess.run(cmd, cwd=cwd, env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                         universal_newlines=True)
    if expect_fail:
        if res.returncode == 0:
            raise RuntimeError("Expected command to FAIL, but succeeded:\n" + res.stdout)
        return res
    if res.returncode != 0:
        raise RuntimeError(
            "Command failed (rc={}):\nSTDOUT:\n{}\nSTDERR:\n{}".format(
                res.returncode, res.stdout, res.stderr
            )
        )
    if not quiet and res.stdout.strip():
        for line in res.stdout.strip().splitlines():
            print("    " + line)
    return res


def read_cmake_cache(build_dir):
    path = os.path.join(build_dir, "CMakeCache.txt")
    settings = {}
    if build_dir and os.path.isfile(path):
        with open(path, "r") as f:
            for line in f:
                entry = re.match(r"^(\w+):(?:BOOL|PATH|FILEPATH|STRING|UNINITIALIZED)=(.*)$", line)
                if entry:
                    settings[entry.group(1)] = entry.group(2)
    if not os.path.isfile(settings.get("CMAKE_CUDA_COMPILER", "")):
        settings.pop("CMAKE_CUDA_COMPILER", None)
    return settings


def cached_backend(cache):
    for name in ("CANN", "MACA", "CUDA", "KUDA"):
        value = cache.get("GUOMI_ENABLE_" + name, "").upper()
        if value in ("ON", "YES", "TRUE", "Y", "1"):
            return name
    return "CPU" if "GUOMI_ENABLE_CUDA" in cache else None


def sm3_build_options(cache, args):
    # Rebuild the same v15 accelerator package, including an explicit SDK
    # outside the system search path.
    vendor_settings = {
        "CANN": ("GUOMI_ASCEND_HOME", "GUOMI_CANN_ARCH", "GUOMI_BISHENG_EXECUTABLE"),
        "MACA": ("GUOMI_MACA_PATH", "GUOMI_MACA_ARCH", "GUOMI_MXCC"),
    }
    backend = cached_backend(cache)
    if backend in vendor_settings:
        options = ["-DGUOMI_ENABLE_CUDA=OFF", "-DGUOMI_ENABLE_{}=ON".format(backend)]
        for key in vendor_settings[backend]:
            if cache.get(key):
                options.append("-D{}={}".format(key, cache[key]))
        return backend, options
    if backend == "KUDA":
        options = ["-DGUOMI_ENABLE_CUDA=OFF", "-DGUOMI_ENABLE_KUDA=ON"]
    elif args.no_cuda or (backend == "CPU" and not (args.cuda_arch or args.cuda_compiler)):
        return "CPU", ["-DGUOMI_ENABLE_CUDA=OFF"]
    else:
        backend = "CUDA"
        options = ["-DGUOMI_ENABLE_CUDA=ON"]
    arch = args.cuda_arch or cache.get("CMAKE_CUDA_ARCHITECTURES") or "native"
    options.append("-DCMAKE_CUDA_ARCHITECTURES=" + arch)
    compiler = args.cuda_compiler or cache.get("CMAKE_CUDA_COMPILER")
    if compiler:
        options.append("-DCMAKE_CUDA_COMPILER=" + compiler)
    return backend, options


def check_sm3_only_symbols(lib_path, exe_path):
    forbidden = [
        r"run_sm[2349]_benchmark",
        r"verify_sm[2349]_cuda",
        r"verify_sm9_standard_vectors",
        r"run_sm9_full_benchmark",
        r"guomi::sm9::",
        r"guomi::sm2::",
        r"guomi::sm4::",
        r"sm9_ibs_sign",
        r"sm9_ibs_verify",
        r"sm9_ibe_kem",
        r"sm2_sign",
        r"sm2_verify",
        r"sm4_ecb_",
        r"sm4_ctr_",
        r"sm4_gcm_(encrypt|decrypt)",
    ]
    for path in (lib_path, exe_path):
        res = run(["nm", "-C", "--defined-only", path], quiet=True)
        hits = []
        for line in res.stdout.splitlines():
            for pat in forbidden:
                if re.search(pat, line):
                    hits.append((pat, line.strip()))
        if hits:
            raise RuntimeError(
                "Forbidden symbols found in {}:\n{}".format(
                    path, "\n".join("  [{}] {}".format(p, l) for p, l in hits[:20])
                )
            )
    print("  [OK] Symbol audit: ZERO SM2/SM4/SM9/benchmark symbols in SM3-only library & consumer")


def check_c_api_exports(so_path, header_path):
    with open(header_path, "r") as f:
        hdr = f.read()
    declared = set(re.findall(r"OPENSMX_API\s+[^(;]*?\b(opensmx_[a-z0-9_]+)\s*\(", hdr))
    if len(declared) < 50:
        raise RuntimeError("Header parse error: expected >= 50 opensmx_* declarations, got {}".format(len(declared)))

    res = run(["nm", "-D", "--defined-only", so_path], quiet=True)
    exported = set()
    leaked = []
    for line in res.stdout.splitlines():
        parts = line.split()
        if len(parts) < 3:
            continue
        sym = parts[2]
        if sym.startswith("_"):
            continue
        if sym.startswith("opensmx_"):
            exported.add(sym)
        else:
            leaked.append(sym)
    missing = sorted(declared - exported)
    extra = sorted(exported - declared)
    if missing or extra or leaked:
        raise RuntimeError(
            "C ABI export mismatch: missing={}, extra={}, leaked={}".format(missing, extra, leaked[:20])
        )
    print("  [OK] C ABI exact export audit: {}/{} declared opensmx_* symbols matched, 0 leaked C++ symbols".format(
        len(exported), len(declared)
    ))


def check_installed_headers_linkable(prefix, components, work_parent, backend):
    """Take address of EVERY non-inline function declared in installed sm*.h and verify clean linking."""
    probe_dir = os.path.join(work_parent, "hdr_link_probe_" + "_".join(components))
    os.makedirs(probe_dir)
    cmake_lines = [
        "cmake_minimum_required(VERSION 3.18)",
        "project(hdr_link_probe LANGUAGES CXX)",
        "set(CMAKE_CXX_STANDARD 17)",
        "set(CMAKE_CXX_STANDARD_REQUIRED ON)",
        "find_package(OpenSMX 15.0 CONFIG REQUIRED COMPONENTS " + " ".join(components) + ")",
    ]
    if backend:
        for name in ("CANN", "MACA", "CUDA", "KUDA"):
            expected = "TRUE" if name == backend else "FALSE"
            cmake_lines.extend([
                'if(NOT "${OPENSMX_%s_ENABLED}" STREQUAL "%s")' % (name, expected),
                '    message(FATAL_ERROR "Incorrect installed OPENSMX_%s_ENABLED flag")' % name,
                'endif()',
            ])
    total_fns = 0
    for algo in components:
        hdr_path = os.path.join(prefix, "include", "guomi_gpu", algo + ".h")
        with open(hdr_path, "r") as f:
            txt = f.read()
        names = [v for v in re.findall(r"^(?!inline)(?:\w+\s+)+(\w+)\s*\(", txt, re.M) if v != "alignas"]
        if not names:
            raise RuntimeError("No function declarations found in " + hdr_path)
        total_fns += len(names)
        cpp = ["#include <guomi_gpu/{}.h>".format(algo)]
        for i, fn in enumerate(names):
            cpp.append("auto volatile p_{} = &guomi::{}::{};".format(i, algo, fn))
        cpp.append("int main() { return 0; }")
        src_file = os.path.join(probe_dir, "probe_{}.cpp".format(algo))
        with open(src_file, "w") as f:
            f.write("\n".join(cpp) + "\n")
        cmake_lines.append("add_executable(probe_{0} probe_{0}.cpp)".format(algo))
        cmake_lines.append("target_link_libraries(probe_{0} PRIVATE OpenSMX::{0})".format(algo))
    with open(os.path.join(probe_dir, "CMakeLists.txt"), "w") as f:
        f.write("\n".join(cmake_lines) + "\n")
    bld = os.path.join(probe_dir, "build")
    run(["cmake", "-S", probe_dir, "-B", bld, "-DCMAKE_BUILD_TYPE=Release", "-DCMAKE_PREFIX_PATH=" + prefix],
        quiet=True)
    run(["cmake", "--build", bld, "-j"], quiet=True)
    print("  [OK] Installed header linkage probe ({}): {}/{} non-inline declarations linked cleanly".format(
        ",".join(components), total_fns, total_fns
    ))


def test_sm3_only(source_dir, backend, backend_options):
    print("\n=== [1/2] Out-of-Tree SM3-Only Build, Install, Header Linkage & Symbol Audit ===")
    work = tempfile.mkdtemp(prefix="opensmx_v13_sm3_")
    try:
        bld = os.path.join(work, "build")
        pfx = os.path.join(work, "prefix")
        cfg = [
            "cmake", "-S", source_dir, "-B", bld,
            "-DCMAKE_BUILD_TYPE=Release",
            "-DCMAKE_INSTALL_PREFIX=" + pfx,
            "-DGUOMI_ENABLE_SM3=ON",
            "-DGUOMI_ENABLE_SM2=OFF",
            "-DGUOMI_ENABLE_SM4=OFF",
            "-DGUOMI_ENABLE_SM9=OFF",
            "-DGUOMI_BUILD_C_API=OFF",
            "-DGUOMI_BUILD_TESTS=OFF",
            "-DGUOMI_BUILD_BENCHMARKS=OFF",
            "-DGUOMI_BUILD_EXAMPLES=OFF",
            "-DGUOMI_BUILD_TOOLS=OFF",
        ]
        cfg.extend(backend_options)
        run(cfg)
        run(["cmake", "--build", bld, "-j"])
        run(["cmake", "--install", bld])

        libdir = os.path.join(pfx, "lib")
        if not os.path.isdir(libdir):
            libdir = os.path.join(pfx, "lib64")
        lib_sm3 = os.path.join(libdir, "libopensmx_sm3.a")
        if not os.path.isfile(lib_sm3):
            raise RuntimeError("Missing installed " + lib_sm3)
        for absent in ("libopensmx_sm2.a", "libopensmx_sm4.a", "libopensmx_sm9.a"):
            if os.path.exists(os.path.join(libdir, absent)):
                raise RuntimeError("Unexpected component installed in SM3-only build: " + absent)

        # Verify 100% of installed sm3.h declarations link cleanly
        check_installed_headers_linkable(pfx, ["sm3"], work, backend)

        # Build & run out-of-tree SM3 consumer
        cbld = os.path.join(work, "consumer_sm3_build")
        run([
            "cmake", "-S", os.path.join(source_dir, "tests/consumer/sm3_only"),
            "-B", cbld, "-DCMAKE_BUILD_TYPE=Release", "-DCMAKE_PREFIX_PATH=" + pfx
        ])
        run(["cmake", "--build", cbld, "-j"])
        exe = os.path.join(cbld, "sm3_consumer")
        run([exe])
        check_sm3_only_symbols(lib_sm3, exe)

        # Negative check: requesting uninstalled SM9 component MUST fail cleanly
        neg_src = os.path.join(work, "neg_sm9")
        os.makedirs(neg_src)
        with open(os.path.join(neg_src, "CMakeLists.txt"), "w") as f:
            f.write("cmake_minimum_required(VERSION 3.18)\n"
                    "project(neg LANGUAGES CXX)\n"
                    "find_package(OpenSMX 15.0 REQUIRED COMPONENTS sm9)\n")
        run([
            "cmake", "-S", neg_src, "-B", os.path.join(work, "neg_build"),
            "-DCMAKE_PREFIX_PATH=" + pfx
        ], expect_fail=True)
        print("  [OK] Missing component negative check (COMPONENTS sm9 rejected cleanly)")
    finally:
        shutil.rmtree(work, ignore_errors=True)


def test_full_install(source_dir, build_dir, backend):
    print("\n=== [2/2] Out-of-Tree Full Install, Header Linkage, C99 ABI, C++17 & pkg-config ===")
    work = tempfile.mkdtemp(prefix="opensmx_v13_full_")
    try:
        pfx = os.path.join(work, "prefix")
        run(["cmake", "--install", build_dir, "--prefix", pfx])

        libdir = os.path.join(pfx, "lib")
        if not os.path.isdir(libdir):
            libdir = os.path.join(pfx, "lib64")
        so_path = os.path.join(libdir, "libopensmx_c.so")
        hdr_c = os.path.join(pfx, "include", "guomi_gpu", "opensmx_c.h")
        if os.path.isfile(so_path):
            check_c_api_exports(so_path, hdr_c)

        # Verify 100% of installed sm2.h/sm3.h/sm4.h/sm9.h declarations link cleanly
        check_installed_headers_linkable(pfx, ["sm2", "sm3", "sm4", "sm9"], work, backend)

        # Pure C99 consumer via find_package(OpenSMX 15.0 REQUIRED COMPONENTS c_api)
        c_bld = os.path.join(work, "c_abi_build")
        run([
            "cmake", "-S", os.path.join(source_dir, "tests/consumer/c_abi_app"),
            "-B", c_bld, "-DCMAKE_BUILD_TYPE=Release", "-DCMAKE_PREFIX_PATH=" + pfx
        ])
        run(["cmake", "--build", c_bld, "-j"])
        run([os.path.join(c_bld, "c_abi_consumer")])

        # Full C++17 consumer via find_package(OpenSMX 15.0 REQUIRED)
        cpp_bld = os.path.join(work, "cpp_full_build")
        run([
            "cmake", "-S", os.path.join(source_dir, "tests/consumer/cpp_full_app"),
            "-B", cpp_bld, "-DCMAKE_BUILD_TYPE=Release", "-DCMAKE_PREFIX_PATH=" + pfx
        ])
        run(["cmake", "--build", cpp_bld, "-j"])
        run([os.path.join(cpp_bld, "cpp_full_consumer")])

        # pkg-config checks (both opensmx-c for C99 AND opensmx for C++17 without --static!)
        pc_dir = os.path.join(libdir, "pkgconfig")
        if shutil.which("pkg-config"):
            env = os.environ.copy()
            env["PKG_CONFIG_PATH"] = pc_dir + (":" + env["PKG_CONFIG_PATH"] if env.get("PKG_CONFIG_PATH") else "")

            if os.path.isfile(os.path.join(pc_dir, "opensmx-c.pc")):
                cflags = run(["pkg-config", "--cflags", "opensmx-c"], env=env, quiet=True).stdout.split()
                # The static C wrapper also needs its private C++ dependencies.
                mode = [] if os.path.isfile(so_path) else ["--static"]
                libs = run(["pkg-config"] + mode + ["--libs", "opensmx-c"], env=env, quiet=True).stdout.split()
                pc_exe = os.path.join(work, "pc_c99_app")
                cc = os.environ.get("CC", "cc")
                run([cc, "-std=c99", "-Wall", "-Wextra", "-Werror",
                     os.path.join(source_dir, "tests/consumer/c_abi_app/main.c")] + cflags + libs + ["-o", pc_exe])
                run([pc_exe])
                print("  [OK] pkg-config opensmx-c direct C99 compile & run")

            if os.path.isfile(os.path.join(pc_dir, "opensmx.pc")):
                cflags = run(["pkg-config", "--cflags", "opensmx"], env=env, quiet=True).stdout.split()
                libs = run(["pkg-config", "--libs", "opensmx"], env=env, quiet=True).stdout.split()
                pc_cpp = os.path.join(work, "pc_cpp_app")
                cxx = os.environ.get("CXX", "c++")
                run([cxx, "-std=c++17", "-O3",
                     os.path.join(source_dir, "tests/consumer/cpp_full_app/main.cpp")] + cflags + libs + ["-o", pc_cpp])
                run([pc_cpp])
                print("  [OK] pkg-config opensmx direct C++17 compile & run (without --static)")
    finally:
        shutil.rmtree(work, ignore_errors=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source-dir", default=os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
    ap.add_argument("--build-dir", default="",
                    help="Install this build and inherit its v15 backend and SDK for the SM3-only check")
    ap.add_argument("--cuda-arch", default="",
                    help="CUDA architecture(s) for SM3-only sub-build (auto-detected from --build-dir/CMakeCache.txt if omitted)")
    ap.add_argument("--cuda-compiler", default="",
                    help="Explicit nvcc path for SM3-only sub-build (auto-detected from --build-dir/CMakeCache.txt if omitted)")
    ap.add_argument("--no-cuda", action="store_true",
                    help="Disable CUDA for the SM3-only build while preserving a cached CANN, MACA or KUDA backend")
    ap.add_argument("--skip-sm3-only", action="store_true")
    args = ap.parse_args()

    cache = read_cmake_cache(args.build_dir)
    backend, options = sm3_build_options(cache, args)
    full_backend = cached_backend(cache)
    cuda_compiler = args.cuda_compiler or cache.get("CMAKE_CUDA_COMPILER")
    if cuda_compiler and (backend in ("CUDA", "KUDA") or full_backend in ("CUDA", "KUDA")):
        bindir = os.path.dirname(os.path.abspath(cuda_compiler))
        os.environ["PATH"] = bindir + os.pathsep + os.environ.get("PATH", "")
        os.environ["CUDAToolkit_ROOT"] = os.path.dirname(bindir)
    if not args.skip_sm3_only:
        test_sm3_only(args.source_dir, backend, options)
    if args.build_dir:
        test_full_install(args.source_dir, os.path.abspath(args.build_dir), full_backend)

    print("\nALL OUT-OF-TREE INSTALL, HEADER-LINKAGE & CONSUMER VERIFICATIONS PASSED!")
    return 0


if __name__ == "__main__":
    sys.exit(main())
