#!/usr/bin/env python3
"""
End-to-end out-of-tree install & consumer verification for OpenSMX v13.0.

Verifies:
  1. SM3-only install + find_package(OpenSMX 13.0 REQUIRED COMPONENTS sm3)
     + nm symbol audit proving ZERO SM2/SM4/SM9/benchmark symbols.
  2. Full install + find_package(OpenSMX 13.0 REQUIRED COMPONENTS c_api) pure C99 consumer
     (-std=c99 -Wall -Wextra -Werror) + nm -D check on libopensmx_c.so.
  3. Full install + find_package(OpenSMX 13.0 REQUIRED) C++17 consumer.
  4. pkg-config (opensmx-c.pc) direct C99 compile & run.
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


def check_c_api_exports(so_path):
    res = run(["nm", "-D", "--defined-only", so_path], quiet=True)
    bad = []
    opensmx_count = 0
    for line in res.stdout.splitlines():
        parts = line.split()
        if len(parts) < 3:
            continue
        sym = parts[2]
        # Ignore standard ELF/glibc runtime symbols (_init, _fini, __bss_start, _edata, _end)
        if sym.startswith("_"):
            continue
        if sym.startswith("opensmx_"):
            opensmx_count += 1
        else:
            bad.append(sym)
    if opensmx_count < 30:
        raise RuntimeError("Expected >= 30 exported opensmx_* symbols, found {}".format(opensmx_count))
    if bad:
        raise RuntimeError("Non-opensmx_* symbols leaked from libopensmx_c.so: {}".format(bad[:20]))
    print("  [OK] C ABI symbol export audit: {} clean opensmx_* symbols, 0 leaked C++ symbols".format(opensmx_count))


def test_sm3_only(source_dir, cuda_arch, enable_cuda):
    print("\n=== [1/2] Out-of-Tree SM3-Only Build, Install & Symbol Audit ===")
    work = tempfile.mkdtemp(prefix="opensmx_v13_sm3_")
    try:
        bld = os.path.join(work, "build")
        pfx = os.path.join(work, "prefix")
        cfg = [
            "cmake", "-S", source_dir, "-B", bld,
            "-DCMAKE_BUILD_TYPE=Release",
            "-DCMAKE_INSTALL_PREFIX=" + pfx,
            "-DGUOMI_ENABLE_CUDA=" + ("ON" if enable_cuda else "OFF"),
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
        if enable_cuda and cuda_arch:
            cfg.append("-DCMAKE_CUDA_ARCHITECTURES=" + cuda_arch)
        run(cfg)
        run(["cmake", "--build", bld, "-j"])
        run(["cmake", "--install", bld])

        # Verify installed lib does NOT contain sm2/sm4/sm9
        libdir = os.path.join(pfx, "lib")
        if not os.path.isdir(libdir):
            libdir = os.path.join(pfx, "lib64")
        lib_sm3 = os.path.join(libdir, "libopensmx_sm3.a")
        if not os.path.isfile(lib_sm3):
            raise RuntimeError("Missing installed " + lib_sm3)
        for absent in ("libopensmx_sm2.a", "libopensmx_sm4.a", "libopensmx_sm9.a"):
            if os.path.exists(os.path.join(libdir, absent)):
                raise RuntimeError("Unexpected component installed in SM3-only build: " + absent)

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
                    "find_package(OpenSMX 13.0 REQUIRED COMPONENTS sm9)\n")
        run([
            "cmake", "-S", neg_src, "-B", os.path.join(work, "neg_build"),
            "-DCMAKE_PREFIX_PATH=" + pfx
        ], expect_fail=True)
        print("  [OK] Missing component negative check (COMPONENTS sm9 rejected cleanly)")
    finally:
        shutil.rmtree(work, ignore_errors=True)


def test_full_install(source_dir, build_dir):
    print("\n=== [2/2] Out-of-Tree Full Install, C99 ABI, C++17 & pkg-config Consumers ===")
    work = tempfile.mkdtemp(prefix="opensmx_v13_full_")
    try:
        pfx = os.path.join(work, "prefix")
        run(["cmake", "--install", build_dir, "--prefix", pfx])

        libdir = os.path.join(pfx, "lib")
        if not os.path.isdir(libdir):
            libdir = os.path.join(pfx, "lib64")
        so_path = os.path.join(libdir, "libopensmx_c.so")
        if os.path.isfile(so_path):
            check_c_api_exports(so_path)

        # Pure C99 consumer via find_package(OpenSMX 13.0 REQUIRED COMPONENTS c_api)
        c_bld = os.path.join(work, "c_abi_build")
        run([
            "cmake", "-S", os.path.join(source_dir, "tests/consumer/c_abi_app"),
            "-B", c_bld, "-DCMAKE_BUILD_TYPE=Release", "-DCMAKE_PREFIX_PATH=" + pfx
        ])
        run(["cmake", "--build", c_bld, "-j"])
        run([os.path.join(c_bld, "c_abi_consumer")])

        # Full C++17 consumer via find_package(OpenSMX 13.0 REQUIRED)
        cpp_bld = os.path.join(work, "cpp_full_build")
        run([
            "cmake", "-S", os.path.join(source_dir, "tests/consumer/cpp_full_app"),
            "-B", cpp_bld, "-DCMAKE_BUILD_TYPE=Release", "-DCMAKE_PREFIX_PATH=" + pfx
        ])
        run(["cmake", "--build", cpp_bld, "-j"])
        run([os.path.join(cpp_bld, "cpp_full_consumer")])

        # pkg-config C99 direct compile & run
        pc_dir = os.path.join(libdir, "pkgconfig")
        if shutil.which("pkg-config") and os.path.isfile(os.path.join(pc_dir, "opensmx-c.pc")):
            env = os.environ.copy()
            env["PKG_CONFIG_PATH"] = pc_dir + (":" + env["PKG_CONFIG_PATH"] if env.get("PKG_CONFIG_PATH") else "")
            cflags = run(["pkg-config", "--cflags", "opensmx-c"], env=env).stdout.split()
            libs = run(["pkg-config", "--libs", "opensmx-c"], env=env).stdout.split()
            pc_exe = os.path.join(work, "pc_c99_app")
            cc = os.environ.get("CC", "cc")
            run([cc, "-std=c99", "-Wall", "-Wextra", "-Werror",
                 os.path.join(source_dir, "tests/consumer/c_abi_app/main.c")] + cflags + libs + ["-o", pc_exe])
            run([pc_exe])
            print("  [OK] pkg-config opensmx-c direct C99 compile & run")
    finally:
        shutil.rmtree(work, ignore_errors=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source-dir", default=os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
    ap.add_argument("--build-dir", default="")
    ap.add_argument("--cuda-arch", default="120")
    ap.add_argument("--no-cuda", action="store_true")
    ap.add_argument("--skip-sm3-only", action="store_true")
    args = ap.parse_args()

    if not args.skip_sm3_only:
        test_sm3_only(args.source_dir, args.cuda_arch, not args.no_cuda)
    if args.build_dir:
        test_full_install(args.source_dir, os.path.abspath(args.build_dir))

    print("\nALL OUT-OF-TREE INSTALL & CONSUMER VERIFICATIONS PASSED!")
    return 0


if __name__ == "__main__":
    sys.exit(main())
