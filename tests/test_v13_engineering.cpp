#include "core/backend_features.h"
#ifdef GUOMI_ENABLE_CANN
#include "core/workspace_internal.h"
#endif
#include "guomi_gpu/backend.h"
#include "guomi_gpu/dispatcher.h"
#include "guomi_gpu/status.h"
#include "guomi_gpu/workspace.h"

#ifdef GUOMI_ENABLE_SM3
#include "guomi_gpu/sm3.h"
#endif
#ifdef GUOMI_ENABLE_SM4
#include "guomi_gpu/sm4.h"
#endif
#ifdef GUOMI_ENABLE_SM2
#include "guomi_gpu/sm2.h"
#endif
#ifdef GUOMI_ENABLE_SM9
#include "guomi_gpu/sm9.h"
#endif
#ifdef GUOMI_BUILD_C_API
#include "guomi_gpu/opensmx_c.h"
#endif

#include <algorithm>
#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <string>
#include <thread>
#include <vector>
#if defined(__linux__) || defined(__unix__)
#include <unistd.h>
#endif

#ifndef OPENSMX_SOURCE_DIR
#define OPENSMX_SOURCE_DIR "."
#endif

#define CHECK(cond, msg) do { \
    if (!(cond)) { \
        std::fprintf(stderr, "FAIL [%s:%d]: %s\n", __FILE__, __LINE__, (msg)); \
        return false; \
    } \
} while (0)

using namespace guomi;

#ifdef GUOMI_ENABLE_CANN
static bool test_cann_secret_scrub() {
    if (!BackendSelector::is_available(BackendSelector::primary_gpu_backend())) return true;
    GpuWorkspace ws;
    CHECK(ws.is_valid(), "CANN secret workspace");
    auto& impl = *ws.impl();
    for (size_t bytes : {4096u, 256u << 10, (8u << 20) + 256u, 16u << 20}) {
        CHECK(impl.ensure_secret_arena(bytes) == Status::Ok, "allocate secret arena");
        impl.begin_secret_frame();
        auto* ptr = impl.bump_secret<uint8_t>(bytes);
        CHECK(ptr && aclrtMemset(ptr, bytes, 0xa5, bytes) == ACL_SUCCESS, "fill secret arena");
        impl.scrub_secret_async();
        CHECK(ws.synchronize() == Status::Ok, "complete secret wipe");
        std::vector<uint8_t> out(bytes, 0xa5);
        CHECK(aclrtMemcpy(out.data(), bytes, ptr, bytes, ACL_MEMCPY_DEVICE_TO_HOST) == ACL_SUCCESS,
              "read back wiped secret arena");
        CHECK(std::all_of(out.begin(), out.end(), [](uint8_t x) { return x == 0; }),
              "secret wipe must cover every byte, including the last partial page");
    }
    return true;
}
#endif


#if (defined(GUOMI_ENABLE_CANN) || defined(GUOMI_ENABLE_MACA)) && (defined(GUOMI_ENABLE_SM3) || defined(GUOMI_ENABLE_SM9))
static bool test_vendor_workspace_sizes() {
    if (!BackendSelector::is_available(BackendSelector::primary_gpu_backend())) return true;
    GpuWorkspace ws;
    const size_t one = 1;
    uint8_t input = 0, result[32]{};
    for (size_t offset : {SIZE_MAX - 1, SIZE_MAX - 256}) {
        // The input span itself fits. Padding or the next slice cannot fit.
#ifdef GUOMI_ENABLE_SM3
        CHECK(sm3::hash_messages_batch(ws, &input, &offset, &one, result, 1) == Status::Overflow,
              "SM3 workspace must reject an overflowing layout");
#endif
#ifdef GUOMI_ENABLE_SM9
        CHECK(sm9::h1_batch(ws, &input, &offset, &one, 1, result, 1) == Status::Overflow,
              "SM9 H1 workspace must reject an overflowing layout");
#endif
        CHECK(ws.stats().alloc_count == 0, "Overflow must be rejected before allocation");
    }
    return true;
}
#endif

static bool test_version_and_status() {
    CHECK(OPENSMX_VERSION_MAJOR == 15, "major version must be 15");
    CHECK(OPENSMX_ABI_VERSION == 1, "ABI version must be 1");
    CHECK(std::strcmp(status_string(Status::Ok), "ok") == 0, "status_string(Ok)");
    CHECK(std::strcmp(status_string(Status::Busy), "stream_busy") == 0, "status_string(Busy)");
    CHECK(std::strcmp(status_string(Status::NotSupported), "not_supported") == 0, "status_string(NotSupported)");

    // Workspace move semantics (works both with and without CUDA)
    GpuWorkspace w1;
    GpuWorkspace w2(std::move(w1));
    GpuWorkspace w3;
    w3 = std::move(w2);
    if (BackendSelector::is_available(BackendSelector::primary_gpu_backend())) {
        CHECK(w3.is_valid(), "workspace must be valid when CUDA available");
        CHECK(w3.synchronize() == Status::Ok, "empty workspace sync must succeed");
        CHECK(w3.query_ready() == Status::Ok, "empty workspace query_ready must be Ok");
    } else {
        CHECK(!w3.is_valid(), "workspace must report invalid when CUDA unavailable");
        CHECK(w3.synchronize() == Status::NotAvailable, "CPU-only workspace sync must return NotAvailable");
        CHECK(w3.query_ready() == Status::NotAvailable, "CPU-only workspace query_ready must return NotAvailable");
    }
    w3.reset_buffers();
    w3.release();
    std::printf("[v13 Test] Version, Status & Workspace lifecycle : PASS\n");
    return true;
}

static std::string make_unique_tmp_dir() {
#if defined(__linux__) || defined(__unix__)
    const char* env_tmp = std::getenv("TMPDIR");
    std::string base = (env_tmp && env_tmp[0]) ? std::string(env_tmp) : std::string("/tmp");
    while (base.size() > 1 && base.back() == '/') base.pop_back();
    std::string tmpl = base + "/opensmx_test_XXXXXX";
    std::vector<char> buf(tmpl.begin(), tmpl.end());
    buf.push_back('\0');
    char* d = ::mkdtemp(buf.data());
    if (d) return std::string(d);
    std::perror("mkdtemp");
#endif
    return std::string();
}

static bool write_text_file(const std::string& path, const std::string& body) {
    std::ofstream ofs(path, std::ios::out | std::ios::trunc);
    if (!ofs) return false;
    ofs << body;
    return ofs.good();
}

static bool test_dispatcher_csv_json_budget() {
    DynamicDispatcher disp;
    const std::string csv_path = std::string(OPENSMX_SOURCE_DIR) + "/benchmarks/results/v13_1_paired_sm3_5060ti.csv";
    Status st = disp.import_paired_sm3_csv(csv_path, 1024);
    CHECK(st == Status::Ok, "import_paired_sm3_csv must succeed");

    const OpCalibration* cal = disp.profile().find(OpKind::Sm3Hash, "external_evp8");
    CHECK(cal != nullptr, "SM3 external_evp8 calibration must exist after CSV import");
    CHECK(cal->crossover_batch == 512u, "5060 Ti paired SM3 CSV crossover must be 512");
    CHECK(cal->points.size() >= 10u, "expected >=10 batch points");
    for (const auto& pt : cal->points) {
        CHECK(pt.cpu_p95_us >= pt.cpu_p50_us && pt.cpu_p95_us > 0.0, "imported CPU P95 must be preserved and >= P50");
        CHECK(pt.gpu_p95_us >= pt.gpu_p50_us && pt.gpu_p95_us > 0.0, "imported GPU P95 must be >= P50");
    }

    size_t rec_1ms = disp.recommend_max_batch(OpKind::Sm3Hash, 1000.0, 0.0, "external_evp8");
    CHECK(rec_1ms == 8192u, "1ms p95 budget max batch on 5060 Ti CSV must be 8192");

    size_t rec_1ms_q500 = disp.recommend_max_batch(OpKind::Sm3Hash, 1000.0, 500.0, "external_evp8");
    CHECK(rec_1ms_q500 == 4096u, "1ms budget with 500us queue wait must recommend 4096");

    // Regression 1 (P1): 70 us budget at N=256x1KiB (where external EVP8 P50=68.4 < 70 < P95=72.0).
    // (a) Same backend ("external_evp8"): MUST use real CPU P95 (72.0 > 70) -> meets_budget == false!
    {
        DispatchConstraints c70{};
        c70.max_p95_us = 70.0;
        c70.expected_cpu_backend = "external_evp8";
        auto d70 = disp.select(OpKind::Sm3Hash, 256, 256 * 1024, c70);
        CHECK(!d70.meets_budget, "70us budget where EVP8 P50<70<P95 MUST report meets_budget=false");
        // Verify imported quantile independently of local GPU model.
        bool checked_256 = false;
        for (const auto& pt : cal->points) {
            if (pt.batch == 256) {
                CHECK(pt.cpu_p50_us < 70.0 && pt.cpu_p95_us > 70.0, "N=256 fixture must bracket 70us");
                checked_256 = true;
            }
        }
        CHECK(checked_256, "missing N=256 point in fixture");
        const auto dev = BackendSelector::query_device(BackendSelector::primary_gpu_backend());
        if (dev.available && dev.name != disp.profile().gpu_name) {
            CHECK(d70.estimated_p95_us == 0.0 && !d70.meets_budget,
                  "foreign GPU profile must not supply a local tail estimate");
        } else if (d70.backend == BackendType::Cpu) {
            CHECK(d70.estimated_p95_us > 70.0, "CPU estimated_p95_us must reflect real CPU P95 (>70us), not P50");
        }
    }
    // (b) Built-in CPU path ("builtin_cpu_1t"): external_evp8 curve MUST NOT claim budget met for builtin_cpu_1t!
    {
        DispatchConstraints c70_builtin{};
        c70_builtin.max_p95_us = 70.0;
        c70_builtin.expected_cpu_backend = "builtin_cpu_1t";
        auto d70b = disp.select(OpKind::Sm3Hash, 256, 256 * 1024, c70_builtin);
        CHECK(!d70b.meets_budget, "external_evp8 profile MUST NOT claim builtin_cpu_1t meets 70us budget");
    }
    // (b2) Legacy CUDA curve MUST NOT claim budget met for built-in workspace CUDA path!
    {
        DispatchConstraints c_leg_ws{};
        c_leg_ws.force_backend = BackendSelector::primary_gpu_backend();
        c_leg_ws.max_p95_us = 5000.0;
        c_leg_ws.expected_cpu_backend = "builtin_cpu_1t";
        auto d_lw = disp.select(OpKind::Sm3Hash, 1024, 1024 * 1024, c_leg_ws);
        CHECK(!d_lw.meets_budget, "legacy_cuda curve must not claim budget met for workspace path");
    }
#ifdef GUOMI_ENABLE_SM3
    // (b3) Built-in sm3_hash_batch executor MUST lock expected_cpu_backend to builtin_cpu_1t (ignore explicit external_evp8)!
    {
        const size_t N256 = 256;
        std::vector<uint8_t> m256(N256 * 1024, 0x42u), out256(N256 * 32, 0u);
        std::vector<size_t> off256(N256), len256(N256, 1024);
        for (size_t i = 0; i < N256; ++i) off256[i] = i * 1024;
        DispatchConstraints c_override{};
        c_override.max_p95_us = 80.0;
        c_override.expected_cpu_backend = "external_evp8";
        DispatchDecision dec_ov{};
        CHECK(disp.sm3_hash_batch(nullptr, m256.data(), off256.data(), len256.data(),
                                  out256.data(), N256, c_override, &dec_ov) == Status::Ok,
              "sm3_hash_batch with explicit external_evp8 constraint must execute safely");
        CHECK(!dec_ov.meets_budget,
              "built-in sm3_hash_batch must NOT report meets_budget=true using external_evp8 curve");
    }
#endif
    // (c) Uncalibrated dispatcher with explicit p95 budget MUST report meets_budget == false!
    {
        DynamicDispatcher uncal;
        DispatchConstraints c100{};
        c100.max_p95_us = 100.0;
        auto du = uncal.select(OpKind::Sm3Hash, 64, 64 * 1024, c100);
        CHECK(!du.meets_budget, "uncalibrated dispatcher cannot claim p95 budget is satisfied");
    }

    const auto local_dev = BackendSelector::query_device(BackendSelector::primary_gpu_backend());
    if (local_dev.available && local_dev.name == disp.profile().gpu_name) {
        DispatchConstraints ext{};
        ext.expected_cpu_backend = "external_evp8";
        auto d_small = disp.select(OpKind::Sm3Hash, 64, 64 * 1024, ext);
        CHECK(d_small.backend == BackendType::Cpu, "batch 64 must select CPU");

        auto d_large = disp.select(OpKind::Sm3Hash, 2048, 2048 * 1024, ext);
        CHECK(d_large.backend == BackendSelector::primary_gpu_backend() && d_large.meets_budget, "batch 2048 must select CUDA");

        DispatchConstraints tight = ext;
        tight.max_p95_us = 1000.0;
        auto d_fit = disp.select(OpKind::Sm3Hash, 8192, 8192 * 1024, tight);
        CHECK(d_fit.backend == BackendSelector::primary_gpu_backend() && d_fit.meets_budget, "batch 8192 must fit 1ms p95 budget");

        auto d_over = disp.select(OpKind::Sm3Hash, 16384, 16384 * 1024, tight);
        CHECK(!d_over.meets_budget, "batch 16384 must flag meets_budget=false under 1ms p95 budget");

        DispatchConstraints force_cpu = ext;
        force_cpu.force_backend = BackendType::Cpu;
        auto d_fcpu = disp.select(OpKind::Sm3Hash, 8192, 8192 * 1024, force_cpu);
        CHECK(d_fcpu.backend == BackendType::Cpu, "force_backend=Cpu must override curve");
    } else if (!local_dev.available) {
        auto d_cpu = disp.select(OpKind::Sm3Hash, 8192, 8192 * 1024);
        CHECK(d_cpu.backend == BackendType::Cpu, "CPU-only build must always route to CPU");
    }

    // Per-process unique temp directory for JSON & negative-control tests
    const std::string tmp_dir = make_unique_tmp_dir();
    CHECK(!tmp_dir.empty(), "failed to create unique temporary directory (check TMPDIR)");
    const std::string tmp_json = tmp_dir + "/profile.json";
    CHECK(disp.save_profile(tmp_json) == Status::Ok, "save_profile JSON must succeed");
    DynamicDispatcher disp2;
    CHECK(disp2.load_profile(tmp_json) == Status::Ok, "load_profile JSON must succeed");

    const OpCalibration* cal2 = disp2.profile().find(OpKind::Sm3Hash, "external_evp8");
    CHECK(cal2 != nullptr && cal2->crossover_batch == 512u, "JSON round-trip crossover mismatch");
    CHECK(cal2->points[0].cpu_p95_us > 0.0, "JSON round-trip must preserve cpu_p95_us");
    CHECK(disp2.recommend_max_batch(OpKind::Sm3Hash, 1000.0, 0.0, "external_evp8") == 8192u,
          "JSON round-trip budget mismatch");

    // Regression 2 (P1): Strict JSON rejection controls (partial schema 1.5, schema 2, missing ops,
    // empty points, reversed P95 < P50, trailing text).
    const std::pair<const char*, const char*> bad_jsons[] = {
        {"schema_1_5", "{\"schema_version\":1.5,\"ops\":[{\"op\":\"sm3_hash\",\"points\":[{\"batch\":64,\"cpu_p50_us\":10,\"cpu_p95_us\":12,\"gpu_p50_us\":50,\"gpu_p95_us\":60}]}]}"},
        {"schema_2",   "{\"schema_version\":2,\"ops\":[{\"op\":\"sm3_hash\",\"points\":[{\"batch\":64,\"cpu_p50_us\":10,\"cpu_p95_us\":12,\"gpu_p50_us\":50,\"gpu_p95_us\":60}]}]}"},
        {"no_ops",     "{\"schema_version\":1,\"gpu_name\":\"test\"}"},
        {"empty_pts",  "{\"schema_version\":1,\"ops\":[{\"op\":\"sm3_hash\",\"points\":[]}]}"},
        {"rev_gpu95",  "{\"schema_version\":1,\"ops\":[{\"op\":\"sm3_hash\",\"points\":[{\"batch\":64,\"cpu_p50_us\":10,\"cpu_p95_us\":12,\"gpu_p50_us\":50,\"gpu_p95_us\":10}]}]}"},
        {"rev_cpu95",  "{\"schema_version\":1,\"ops\":[{\"op\":\"sm3_hash\",\"points\":[{\"batch\":64,\"cpu_p50_us\":10,\"cpu_p95_us\":5,\"gpu_p50_us\":50,\"gpu_p95_us\":60}]}]}"},
        {"dup_curve",  "{\"schema_version\":1,\"gpu_name\":\"G\",\"ops\":[{\"op\":\"sm3_hash\",\"cpu_backend\":\"builtin_cpu_1t\",\"points\":[{\"batch\":64,\"cpu_p50_us\":10,\"cpu_p95_us\":12,\"gpu_p50_us\":50,\"gpu_p95_us\":60}]},{\"op\":\"sm3_hash\",\"cpu_backend\":\"builtin_cpu_1t\",\"points\":[{\"batch\":64,\"cpu_p50_us\":20,\"cpu_p95_us\":25,\"gpu_p50_us\":50,\"gpu_p95_us\":60}]}]}"},
        {"trailing",   "{\"schema_version\":1,\"ops\":[{\"op\":\"sm3_hash\",\"points\":[{\"batch\":64,\"cpu_p50_us\":10,\"cpu_p95_us\":12,\"gpu_p50_us\":50,\"gpu_p95_us\":60}]}]} junk"}
    };
    for (const auto& kv : bad_jsons) {
        std::string p = tmp_dir + "/" + kv.first + ".json";
        CHECK(write_text_file(p, kv.second), "write bad json fixture");
        DynamicDispatcher bad_d;
        CHECK(bad_d.load_profile(p) != Status::Ok, std::string("load_profile must reject ").append(kv.first).c_str());
        std::remove(p.c_str());
    }

    // Missing gpu_name JSON MUST NOT claim local GPU budget satisfaction!
    {
        std::string p = tmp_dir + "/no_gpu_name.json";
        const char* no_gpu =
            "{\"schema_version\":1,\"ops\":[{\"op\":\"sm3_hash\",\"cpu_backend\":\"builtin_cpu_1t\","
            "\"gpu_path\":\"workspace_cuda\",\"points\":[{\"batch\":64,\"cpu_p50_us\":500,\"cpu_p95_us\":600,"
            "\"gpu_p50_us\":50,\"gpu_p95_us\":60},{\"batch\":1024,\"cpu_p50_us\":5000,\"cpu_p95_us\":6000,"
            "\"gpu_p50_us\":100,\"gpu_p95_us\":120}]}]}";
        CHECK(write_text_file(p, no_gpu), "write no_gpu_name fixture");
        DynamicDispatcher ng;
        CHECK(ng.load_profile(p) == Status::Ok, "missing gpu_name JSON may load for inspection");
        DispatchConstraints c_ng{};
        c_ng.force_backend = BackendSelector::primary_gpu_backend();
        c_ng.max_p95_us = 300.0;
        c_ng.expected_cpu_backend = "builtin_cpu_1t";
        auto d_ng = ng.select(OpKind::Sm3Hash, 1024, 1024 * 1024, c_ng);
        CHECK(!d_ng.meets_budget, "profile without gpu_name must NOT promise local GPU budget met");
        std::remove(p.c_str());
    }

    // Regression 3 (P1): Strict CSV rejection controls + cross-machine metadata honesty
    const char* hdr = "gpu,threads,process,batch,rep,position,method,us\n";
    const std::string valid_foreign_csv = std::string(hdr) +
        "\"Mock Foreign GPU 9999\",8,1,64,0,0,EVP8,20.0\n"
        "\"Mock Foreign GPU 9999\",8,1,64,0,1,GPU,90.0\n"
        "\"Mock Foreign GPU 9999\",8,1,64,0,2,EVP1,120.0\n"
        "\"Mock Foreign GPU 9999\",8,1,1024,0,0,EVP8,280.0\n"
        "\"Mock Foreign GPU 9999\",8,1,1024,0,1,GPU,160.0\n"
        "\"Mock Foreign GPU 9999\",8,1,1024,0,2,EVP1,1950.0\n";
    {
        std::string p = tmp_dir + "/foreign_valid.csv";
        CHECK(write_text_file(p, valid_foreign_csv), "write foreign csv");
        DynamicDispatcher fd;
        CHECK(fd.import_paired_sm3_csv(p, 1024) == Status::Ok, "valid foreign CSV must import");
        CHECK(fd.profile().gpu_name == "Mock Foreign GPU 9999", "foreign gpu_name preserved");
        CHECK(fd.profile().compute_cap == "unknown" && fd.profile().sm_count == 0,
              "foreign GPU import must NOT mix local compute_cap/sm_count");
        // Cross-device CSV merge onto existing populated profile MUST be rejected!
        DynamicDispatcher disp_copy(disp.profile());
        CHECK(disp_copy.import_paired_sm3_csv(p, 1024) == Status::InvalidArg,
              "cross-device CSV import onto populated profile must return InvalidArg");
        std::remove(p.c_str());
    }

    const std::pair<const char*, std::string> bad_csvs[] = {
        {"zero_us", std::string(hdr) +
            "\"G\",8,1,64,0,0,EVP8,20.0\n\"G\",8,1,64,0,1,GPU,0\n\"G\",8,1,1024,0,0,EVP8,200.0\n\"G\",8,1,1024,0,1,GPU,100.0\n"},
        {"neg_us", std::string(hdr) +
            "\"G\",8,1,64,0,0,EVP8,20.0\n\"G\",8,1,64,0,1,GPU,-1\n\"G\",8,1,1024,0,0,EVP8,200.0\n\"G\",8,1,1024,0,1,GPU,100.0\n"},
        {"nan_us", std::string(hdr) +
            "\"G\",8,1,64,0,0,EVP8,20.0\n\"G\",8,1,64,0,1,GPU,nan\n\"G\",8,1,1024,0,0,EVP8,200.0\n\"G\",8,1,1024,0,1,GPU,100.0\n"},
        {"inf_us", std::string(hdr) +
            "\"G\",8,1,64,0,0,EVP8,20.0\n\"G\",8,1,64,0,1,GPU,inf\n\"G\",8,1,1024,0,0,EVP8,200.0\n\"G\",8,1,1024,0,1,GPU,100.0\n"},
        {"mixed_gpu", std::string(hdr) +
            "\"G1\",8,1,64,0,0,EVP8,20.0\n\"G1\",8,1,64,0,1,GPU,90.0\n\"G2\",8,1,1024,0,0,EVP8,200.0\n\"G2\",8,1,1024,0,1,GPU,100.0\n"},
        {"mixed_thr", std::string(hdr) +
            "\"G\",8,1,64,0,0,EVP8,20.0\n\"G\",8,1,64,0,1,GPU,90.0\n\"G\",4,1,1024,0,0,EVP4,200.0\n\"G\",4,1,1024,0,1,GPU,100.0\n"},
        {"one_batch", std::string(hdr) +
            "\"G\",8,1,64,0,0,EVP8,20.0\n\"G\",8,1,64,0,1,GPU,90.0\n"},
        {"incomplete", std::string(hdr) +
            "\"G\",8,1,64,0,0,EVP8,20.0\n\"G\",8,1,64,0,1,GPU,90.0\n\"G\",8,1,1024,0,0,EVP8,200.0\n"},
        {"duplicate", std::string(hdr) +
            "\"G\",8,1,64,0,0,EVP8,20.0\n\"G\",8,1,64,0,1,GPU,90.0\n\"G\",8,1,64,0,1,GPU,90.0\n\"G\",8,1,1024,0,0,EVP8,200.0\n\"G\",8,1,1024,0,1,GPU,100.0\n"},
        {"thr_method_mismatch", std::string(hdr) +
            "\"G\",4,1,64,0,0,EVP8,20.0\n\"G\",4,1,64,0,1,GPU,90.0\n\"G\",4,1,1024,0,0,EVP8,200.0\n\"G\",4,1,1024,0,1,GPU,100.0\n"},
        {"bad_method_suffix", std::string(hdr) +
            "\"G\",8,1,64,0,0,EVPnotanumber,20.0\n\"G\",8,1,64,0,1,GPU,90.0\n\"G\",8,1,1024,0,0,EVPnotanumber,200.0\n\"G\",8,1,1024,0,1,GPU,100.0\n"},
        {"missing_position_col", "gpu,threads,process,batch,rep,method,us\n"
            "\"G\",8,1,64,0,EVP8,20.0\n\"G\",8,1,64,0,GPU,90.0\n\"G\",8,1,1024,0,EVP8,200.0\n\"G\",8,1,1024,0,GPU,100.0\n"}
    };
    for (const auto& kv : bad_csvs) {
        std::string p = tmp_dir + "/" + kv.first + ".csv";
        CHECK(write_text_file(p, kv.second), "write bad csv fixture");
        DynamicDispatcher bd;
        CHECK(bd.import_paired_sm3_csv(p, 1024) != Status::Ok, std::string("import_paired_sm3_csv must reject ").append(kv.first).c_str());
        std::remove(p.c_str());
    }

    std::remove(tmp_json.c_str());
#if defined(__linux__) || defined(__unix__)
    ::rmdir(tmp_dir.c_str());
#endif

    // dispatch_custom callback routing test
    int cpu_called = 0, gpu_called = 0;
    DispatchConstraints custom_c{};
    custom_c.expected_cpu_backend = "external_evp8";
    Status dst = disp2.dispatch_custom(
        OpKind::Sm3Hash, 32, 32 * 1024, custom_c,
        [&]() { ++cpu_called; return Status::Ok; },
        [&]() { ++gpu_called; return Status::Ok; });
    CHECK(dst == Status::Ok && cpu_called == 1 && gpu_called == 0, "dispatch_custom small batch -> CPU");

    std::printf("[v13 Test] DynamicDispatcher P95, strict CSV/JSON: PASS\n");
    return true;
}

#ifdef GUOMI_ENABLE_SM3
static bool test_sm3_workspace_and_dispatch() {
    const size_t N = 1024;
    const size_t L = 257;
    std::vector<uint8_t> msgs(N * L);
    std::vector<size_t> off(N), len(N, L);
    for (size_t i = 0; i < msgs.size(); ++i) msgs[i] = uint8_t(i * 37u + 11u + (i >> 8));
    for (size_t i = 0; i < N; ++i) off[i] = i * L;

    std::vector<uint8_t> d_cpu(N * 32), d_gpu(N * 32), d_disp(N * 32);
    CHECK(sm3::hash_messages_batch_cpu(msgs.data(), off.data(), len.data(), d_cpu.data(), N) == Status::Ok,
          "SM3 CPU batch must succeed");

    DynamicDispatcher disp;
    if (!BackendSelector::is_available(BackendSelector::primary_gpu_backend())) {
        DispatchDecision dec{};
        CHECK(disp.sm3_hash_batch(nullptr, msgs.data(), off.data(), len.data(), d_disp.data(), N, {}, &dec) == Status::Ok,
              "SM3 dispatcher CPU-only must succeed");
        CHECK(dec.backend == BackendType::Cpu, "SM3 CPU-only must select Cpu");
        CHECK(std::memcmp(d_cpu.data(), d_disp.data(), N * 32) == 0, "SM3 CPU-only digest mismatch");
        std::printf("[v13 Test] SM3 Dispatcher (CPU-only)             : PASS\n");
        return true;
    }

    // Include a partial final chunk on both sides of the staging threshold.
    // A stride of 1152 also exercises non-integral messages per MiB.
    for (size_t count : {1u, 31u, 33u, 32769u, 32771u}) {
        const size_t stride = count == 32771u ? 1152u : count > 33u ? 512u : 256u;
        std::vector<uint8_t> packed(count * stride);
        std::vector<size_t> offs(count), lens(count, stride);
        std::vector<uint8_t> ref(count * 32), out(count * 32);
        for (size_t i = 0; i < count; ++i) {
            offs[i] = i * stride;
            std::memcpy(packed.data() + offs[i], msgs.data() + (i % N) * L, L < stride ? L : stride);
            packed[offs[i]] ^= uint8_t(i);
            packed[offs[i] + 1] ^= uint8_t(i >> 8);
        }
        CHECK(sm3::hash_messages_batch_cpu(packed.data(), offs.data(), lens.data(), ref.data(), count)
                  == Status::Ok, "SM3 partial warp reference");
        CHECK(sm3::hash_messages_batch_cuda(packed.data(), offs.data(), lens.data(), out.data(), count)
                  && ref == out, "SM3 partial warp");
        if (packed.size() >= (32u << 20)) {
            auto alias = packed;
            auto* tail = alias.data() + alias.size() - ref.size();
            CHECK(sm3::hash_messages_batch_cuda(alias.data(), offs.data(), lens.data(), tail, count)
                      && std::equal(ref.begin(), ref.end(), tail), "SM3 output overlaps final input chunk");
        }
        CHECK(sm3::hmac_messages_batch_cpu(msgs.data(), 16, packed.data(), offs.data(), lens.data(),
                                           ref.data(), count) == Status::Ok, "HMAC partial warp reference");
        CHECK(sm3::hmac_messages_batch_cuda(msgs.data(), 16, packed.data(), offs.data(), lens.data(),
                                            out.data(), count) && ref == out, "HMAC partial warp");
        std::vector<size_t> key_lens(count, 32u);
        if (count > 32768u) {
            std::vector<size_t> key_off(count);
            for (size_t i = 0; i < count; ++i) key_off[i] = 32 * i;
            // First run with a fixed stride, then break it only at the
            // last message to exercise the general path on the same batch.
            for (size_t last : {32u * (count - 1u), size_t(0)}) {
                key_off.back() = last;
                CHECK(sm3::hmac_multi_key_batch_cpu(packed.data(), key_off.data(), key_lens.data(),
                                                     packed.data(), offs.data(), lens.data(), ref.data(),
                                                     count) == Status::Ok, "HMAC key stride CPU");
                CHECK(sm3::hmac_multi_key_batch_cuda(packed.data(), key_off.data(), key_lens.data(),
                                                      packed.data(), offs.data(), lens.data(), out.data(),
                                                      count) && ref == out, "HMAC key stride and partial chunk");
                if (last && packed.size() >= (32u << 20)) {
                    // An early GPU result would overwrite a key in the CPU suffix.
                    std::vector<uint8_t> alias(2 * ref.size() + 2, 0xa5);
                    auto* keys = alias.data() + 1;
                    std::copy_n(packed.data(), ref.size(), keys);
                    auto* macs = keys + last;
                    CHECK(sm3::hmac_multi_key_batch_cuda(keys, key_off.data(), key_lens.data(),
                                                        packed.data(), offs.data(), lens.data(), macs, count)
                              && std::equal(ref.begin(), ref.end(), macs) && macs[ref.size()] == 0xa5,
                          "SM3 packed HMAC output overlaps the unaligned final key");
                }
            }
        }
        key_lens[0] = 7u;
        if (count > 1u) key_lens[count - 1] = 1u;
        CHECK(sm3::hmac_multi_key_batch_cpu(packed.data(), offs.data(), key_lens.data(), packed.data(),
                                             offs.data(), lens.data(), ref.data(), count) == Status::Ok,
              "Multi-key HMAC partial warp reference");
        CHECK(sm3::hmac_multi_key_batch_cuda(packed.data(), offs.data(), key_lens.data(), packed.data(),
                                              offs.data(), lens.data(), out.data(), count) && ref == out,
              "Multi-key HMAC partial warp");
    }
    GpuWorkspace ws;
    // First call allocates buffers
    CHECK(sm3::hash_messages_batch(ws, msgs.data(), off.data(), len.data(), d_gpu.data(), N) == Status::Ok,
          "SM3 GPU workspace batch #1");
    CHECK(std::memcmp(d_cpu.data(), d_gpu.data(), N * 32) == 0, "SM3 GPU #1 mismatch vs CPU");

    auto st1 = ws.stats();
    CHECK(st1.current_device_bytes > 0 && st1.alloc_count > 0, "SM3 workspace should allocate once");

    // 10 repeated calls must perform ZERO additional cudaMalloc!
    for (int iter = 0; iter < 10; ++iter) {
        std::fill(d_gpu.begin(), d_gpu.end(), 0u);
        CHECK(sm3::hash_messages_batch_async(ws, msgs.data(), off.data(), len.data(), d_gpu.data(), N) == Status::Ok,
              "SM3 async launch");
        CHECK(ws.synchronize() == Status::Ok, "SM3 async synchronize");
        CHECK(std::memcmp(d_cpu.data(), d_gpu.data(), N * 32) == 0, "SM3 async result mismatch");
    }
    auto st2 = ws.stats();
    CHECK(st2.alloc_count == st1.alloc_count, "zero reallocations expected on warm SM3 workspace");
    CHECK(st2.reuse_hits >= st1.reuse_hits + 10u, "workspace reuse_hits must increment");

    // Release and verify seamless re-allocation
    ws.release();
    CHECK(ws.stats().current_device_bytes == 0, "release() must free device arena");
    CHECK(sm3::hash_messages_batch(ws, msgs.data(), off.data(), len.data(), d_gpu.data(), N) == Status::Ok,
          "SM3 after release() must reallocate cleanly");
    CHECK(std::memcmp(d_cpu.data(), d_gpu.data(), N * 32) == 0, "SM3 post-release mismatch");

    // Failure recovery on same workspace
    CHECK(sm3::hash_messages_batch(ws, nullptr, off.data(), len.data(), d_gpu.data(), N) == Status::InvalidArg,
          "SM3 null msgs must return InvalidArgument");
    CHECK(sm3::hash_messages_batch(ws, msgs.data(), off.data(), len.data(), d_gpu.data(), N) == Status::Ok,
          "SM3 workspace must recover cleanly after InvalidArgument");

    // Live SM3 calibrator + dynamic execution (small -> CPU, large -> CUDA)
    CHECK(disp.calibrate_sm3(ws, 1024, 3) == Status::Ok, "live calibrate_sm3 must succeed");
    DispatchDecision dec_small{}, dec_large{};
    CHECK(disp.sm3_hash_batch(&ws, msgs.data(), off.data(), len.data(), d_disp.data(), 1, {}, &dec_small) == Status::Ok,
          "dispatcher SM3 N=1");
    CHECK(dec_small.backend == BackendType::Cpu, "N=1 SM3 must route to CPU");
    CHECK(std::memcmp(d_cpu.data(), d_disp.data(), 32) == 0, "N=1 SM3 digest mismatch");

    CHECK(disp.sm3_hash_batch(&ws, msgs.data(), off.data(), len.data(), d_disp.data(), N, {}, &dec_large) == Status::Ok,
          "dispatcher SM3 N=1024");
    CHECK(dec_large.backend == BackendSelector::primary_gpu_backend(), "N=1024 SM3 must route to the accelerator");
    CHECK(std::memcmp(d_cpu.data(), d_disp.data(), N * 32) == 0, "N=1024 SM3 digest mismatch");

    std::printf("[v13 Test] SM3 Workspace reuse, async & dispatch : PASS (allocs=%zu, reuse_hits=%zu)\n",
                st2.alloc_count, st2.reuse_hits);
    return true;
}
#endif

#ifdef GUOMI_ENABLE_SM4
static bool test_sm4_workspace_and_dispatch() {
    const uint8_t key[16] = {0x01,0x23,0x45,0x67,0x89,0xab,0xcd,0xef,0xfe,0xdc,0xba,0x98,0x76,0x54,0x32,0x10};
    const uint8_t iv[16]  = {0xf0,0xe1,0xd2,0xc3,0xb4,0xa5,0x96,0x87,0x78,0x69,0x5a,0x4b,0x3c,0x2d,0x1e,0x0f};
    const size_t N_BYTES = 131072; // 128 KiB (8192 blocks)
    std::vector<uint8_t> pt(N_BYTES), ct_cpu(N_BYTES), ct_gpu(N_BYTES), rt(N_BYTES);
    for (size_t i = 0; i < N_BYTES; ++i) pt[i] = (uint8_t)((i * 73u + 5u) & 0xFFu);

    sm4::Sm4CtrState st_cpu{};
    sm4::sm4_ctr_init(st_cpu, key, iv, sm4::CtrMode::CTR128);
    CHECK(sm4::sm4_ctr_crypt_cpu(st_cpu, pt.data(), ct_cpu.data(), N_BYTES) == Status::Ok, "SM4-CTR CPU");

    if (!BackendSelector::is_available(BackendSelector::primary_gpu_backend())) {
        DynamicDispatcher disp;
        sm4::Sm4CtrState st_d{};
        sm4::sm4_ctr_init(st_d, key, iv, sm4::CtrMode::CTR128);
        DispatchDecision dec{};
        CHECK(disp.sm4_ctr_crypt(nullptr, st_d, pt.data(), ct_gpu.data(), N_BYTES, false, {}, &dec) == Status::Ok,
              "SM4-CTR dispatcher CPU-only");
        CHECK(dec.backend == BackendType::Cpu && std::memcmp(ct_cpu.data(), ct_gpu.data(), N_BYTES) == 0,
              "SM4-CTR CPU-only mismatch");
        std::printf("[v13 Test] SM4 Dispatcher (CPU-only)             : PASS\n");
        return true;
    }

    GpuWorkspace ws;
    // Segmented CTR streaming on workspace (odd chunk sizes + large chunk)
    sm4::Sm4CtrState st_gpu{};
    sm4::sm4_ctr_init(st_gpu, key, iv, sm4::CtrMode::CTR128);
    CHECK(sm4::ctr_crypt(ws, st_gpu, pt.data(), ct_gpu.data(), 13) == Status::Ok, "SM4-CTR seg 1");
    CHECK(sm4::ctr_crypt(ws, st_gpu, pt.data() + 13, ct_gpu.data() + 13, 37) == Status::Ok, "SM4-CTR seg 2");
    CHECK(sm4::ctr_crypt(ws, st_gpu, pt.data() + 50, ct_gpu.data() + 50, N_BYTES - 50) == Status::Ok, "SM4-CTR seg 3");
    CHECK(std::memcmp(ct_cpu.data(), ct_gpu.data(), N_BYTES) == 0, "SM4-CTR workspace segmented mismatch");

    // Async ECB encrypt + decrypt roundtrip
    CHECK(sm4::ecb_crypt_async(ws, key, pt.data(), ct_gpu.data(), N_BYTES, false) == Status::Ok, "SM4-ECB async enc");
    CHECK(ws.synchronize() == Status::Ok, "SM4-ECB async enc sync");
    CHECK(sm4::ecb_crypt_async(ws, key, ct_gpu.data(), rt.data(), N_BYTES, true) == Status::Ok, "SM4-ECB async dec");
    CHECK(ws.synchronize() == Status::Ok, "SM4-ECB async dec sync");
    CHECK(std::memcmp(pt.data(), rt.data(), N_BYTES) == 0, "SM4-ECB async roundtrip mismatch");

    // Each span end fits in size_t. Alignment or the second message slice
    // would overflow, so validation must stop before issuing a transfer.
    for (size_t off : {SIZE_MAX - 1, SIZE_MAX / 2}) {
        const size_t zero = 0, one = 1;
        uint8_t tag[16]{}, valid = 0xa5, out = 0x5a;
        CHECK(sm4::gcm_encrypt_batch(ws, key, iv, nullptr, &zero, &zero,
                                     pt.data(), &out, &off, &one, tag, 16, 1) == Status::Overflow,
              "SM4-GCM reject oversized encryption workspace");
        CHECK(sm4::gcm_decrypt_batch(ws, key, iv, nullptr, &zero, &zero,
                                     pt.data(), &out, &off, &one, tag, 16, &valid, 1) == Status::Overflow,
              "SM4-GCM reject oversized decryption workspace");
        CHECK(out == 0x5a && valid == 0xa5, "SM4-GCM overflow changed output");
    }

    // Live SM4 calibrator + dispatcher
    DynamicDispatcher disp;
    CHECK(disp.calibrate_sm4(ws, OpKind::Sm4Ctr, 3) == Status::Ok, "calibrate_sm4 CTR");
    DispatchDecision dec_s{}, dec_l{};
    sm4::Sm4CtrState s1{}, s2{};
    sm4::sm4_ctr_init(s1, key, iv, sm4::CtrMode::CTR128);
    sm4::sm4_ctr_init(s2, key, iv, sm4::CtrMode::CTR128);
    CHECK(disp.sm4_ctr_crypt(&ws, s1, pt.data(), rt.data(), 256, false, {}, &dec_s) == Status::Ok, "disp SM4 small");
    CHECK(dec_s.backend == BackendType::Cpu, "256B SM4-CTR must route to CPU");
    CHECK(std::memcmp(ct_cpu.data(), rt.data(), 256) == 0, "disp SM4 small mismatch");

    CHECK(disp.sm4_ctr_crypt(&ws, s2, pt.data(), rt.data(), N_BYTES, false, {}, &dec_l) == Status::Ok, "disp SM4 large");
    CHECK(dec_l.backend == BackendSelector::primary_gpu_backend(), "128KiB SM4-CTR must route to the accelerator");
    CHECK(std::memcmp(ct_cpu.data(), rt.data(), N_BYTES) == 0, "disp SM4 large mismatch");

    std::printf("[v13 Test] SM4 Workspace, async ECB & dispatch   : PASS\n");
    return true;
}
#endif

#if defined(GUOMI_ENABLE_SM4) && defined(GUOMI_HAS_ACCELERATOR)
static bool test_sm4_chunk_boundaries() {
    if (!BackendSelector::is_available(BackendSelector::primary_gpu_backend())) return true;
    // Two full transfers plus a short final transfer, with and without
    // complete GHASH tiles and a partial host-side block.
    constexpr size_t boundary = 32u << 20;
    const size_t bytes = boundary + 16384u + 53u;
    uint8_t key[16] = {13}, iv[17] = {25}, aad[39] = {81}, tag[16], expected[16];
    std::vector<uint8_t> pt(bytes), ct(bytes), ref(bytes);
    for (size_t i = 0; i < bytes; ++i) pt[i] = uint8_t(i * 71u + (i >> 15) + (i >> 24));
    for (size_t len : {boundary + 16u, bytes}) {
        // In-place runs use the unsplit implementation.
        ++iv[0];
        ref = pt;
        CHECK(sm4::sm4_gcm_encrypt_cuda(key, iv, sizeof iv, aad, sizeof aad, ref.data(), ref.data(),
                                        len, expected), "GCM in-place reference");
        CHECK(sm4::sm4_gcm_encrypt_cuda(key, iv, sizeof iv, aad, sizeof aad, pt.data(), ct.data(),
                                        len, tag), "GCM chunked encryption");
        CHECK(std::memcmp(ct.data(), ref.data(), len) == 0 && !std::memcmp(tag, expected, 16),
              "GCM chunked payload and tag");
        tag[0] ^= 1;
        CHECK(!sm4::sm4_gcm_decrypt_cuda(key, iv, sizeof iv, aad, sizeof aad, ct.data(), ct.data(),
                                         len, tag) && std::memcmp(ct.data(), ref.data(), len) == 0,
              "GCM invalid tag must leave ciphertext intact");

        tag[0] ^= 1;
        std::fill(ref.begin(), ref.end(), 0xa5);
        // Cover both a complete block in the CPU suffix and the final byte.
        for (size_t pos : {len - 31u, len - 1u}) {
            ct[pos] ^= 1;
            CHECK(!sm4::sm4_gcm_decrypt_cuda(key, iv, sizeof iv, aad, sizeof aad, ct.data(), ref.data(),
                                             len, tag), "GCM accepted modified suffix");
            CHECK(std::all_of(ref.begin(), ref.end(), [](uint8_t x) { return x == 0xa5; }),
                  "GCM released plaintext before authentication");
            ct[pos] ^= 1;
        }
        CHECK(sm4::sm4_gcm_decrypt_cuda(key, iv, sizeof iv, aad, sizeof aad, ct.data(), ref.data(),
                                        len, tag) && std::equal(pt.begin(), pt.begin() + len, ref.begin()),
              "GCM authenticated output with a short final chunk");
    }
    const size_t len = boundary + 48u;
    ref = pt;
    CHECK(sm4::sm4_ecb_crypt_cuda(key, ref.data(), ref.data(), len, false), "ECB in-place reference");
    CHECK(sm4::sm4_ecb_crypt_cuda(key, pt.data(), ct.data(), len, false) &&
          std::memcmp(ct.data(), ref.data(), len) == 0, "ECB chunked encryption");
    CHECK(sm4::sm4_ecb_crypt_cuda(key, ct.data(), ref.data(), len, true) &&
          std::memcmp(pt.data(), ref.data(), len) == 0, "ECB chunked decryption");

    // Consume five bytes first. The second call starts in a buffered block,
    // spans a large transfer and ends in another partial block. Near the end
    // the low word must wrap for CTR32 and propagate a carry for CTR128.
    auto same_state = [](const sm4::Sm4CtrState& a, const sm4::Sm4CtrState& b) {
        return !std::memcmp(a.key, b.key, 16) && !std::memcmp(a.ctr, b.ctr, 16) &&
               !std::memcmp(a.ks_buf, b.ks_buf, 16) && a.ks_used == b.ks_used &&
               a.blocks_processed == b.blocks_processed && a.mode == b.mode &&
               a.ctr128_wrapped == b.ctr128_wrapped;
    };
    for (unsigned test = 0; test < 3; ++test) {
        const auto mode = test == 2 ? sm4::CtrMode::CTR32 : sm4::CtrMode::CTR128;
        uint8_t counter[16] = {uint8_t(41 + test)};
        const uint32_t low = test == 0 ? 7u : 0u - uint32_t(bytes / 16u - 2u);
        for (unsigned i = 0; i < 4; ++i) counter[15 - i] = uint8_t(low >> (8 * i));
        sm4::Sm4CtrState gpu{};
        sm4::sm4_ctr_init(gpu, key, counter, mode);
        auto cpu = gpu;
        CHECK(sm4::sm4_ctr_crypt_cpu(cpu, pt.data(), ref.data(), bytes) == Status::Ok &&
              sm4::sm4_ctr_crypt_cuda(gpu, pt.data(), ct.data(), 5) &&
              sm4::sm4_ctr_crypt_cuda(gpu, pt.data() + 5, ct.data() + 5, bytes - 5) &&
              ref == ct && same_state(cpu, gpu), "CTR segmented output or counter carry");
        if (test == 0) continue;
        if (mode == sm4::CtrMode::CTR32) gpu.blocks_processed = (1ULL << 32) - 1;
        else std::memset(gpu.ctr, 0xff, 16);
        const auto saved = gpu;
        std::fill(ct.begin(), ct.end(), 0xa5);
        CHECK(!sm4::sm4_ctr_crypt_cuda(gpu, pt.data(), ct.data(), bytes) && same_state(saved, gpu) &&
              std::all_of(ct.begin(), ct.end(), [](uint8_t x) { return x == 0xa5; }),
              "CTR exhaustion changed state or output");
    }
    return true;
}

static bool test_sm4_dense_packets() {
    if (!BackendSelector::is_available(BackendSelector::primary_gpu_backend())) return true;
    // Above 8 MiB, with a partial final group, mixed AAD and truncated tags.
    constexpr size_t n = 8197, size = 1024, tag = 13;
    std::vector<uint8_t> keys(n * 16), ivs(n * 12), aad(n * 33), pt(n * size);
    std::vector<uint8_t> ct(pt.size()), ref(pt.size()), tags(n * tag), expected(n * tag);
    std::vector<size_t> ao(n), al(n), mo(n), ml(n, size);
    for (auto* data : {&keys, &ivs, &aad, &pt})
        for (size_t j = 0; j < data->size(); ++j) (*data)[j] = uint8_t(j * 71u + (j >> 7) + (j >> 16));
    for (size_t i = 0; i < n; ++i) {
        keys[16 * i] = uint8_t(i);
        keys[16 * i + 1] = uint8_t(i >> 8);
        ao[i] = i * 33;
        al[i] = i % 34;
        mo[i] = i * size;
    }
    CHECK(sm4::sm4_gcm_encrypt_batch_cpu(keys.data(), ivs.data(), aad.data(), ao.data(), al.data(),
              pt.data(), ref.data(), mo.data(), ml.data(), expected.data(), tag, n) == Status::Ok &&
          sm4::sm4_gcm_encrypt_batch_cuda(keys.data(), ivs.data(), aad.data(), ao.data(), al.data(),
              pt.data(), ct.data(), mo.data(), ml.data(), tags.data(), tag, n) &&
          ct == ref && tags == expected, "GCM dense batch ciphertext or tags");

    // Corrupt the GPU prefix and two records in the final SIMD group.
    tags[0] ^= 1;
    tags[(n - 7) * tag - 1] ^= 1;
    ct.back() ^= 1;
    std::vector<uint8_t> valid(n, 0xa5), zero(size);
    std::fill(ref.begin(), ref.end(), 0xa5);
    CHECK(sm4::sm4_gcm_decrypt_batch_cuda(keys.data(), ivs.data(), aad.data(), ao.data(), al.data(),
              ct.data(), ref.data(), mo.data(), ml.data(), tags.data(), tag, valid.data(), n),
          "GCM dense batch decryption");
    for (size_t i = 0; i < n; ++i) {
        const bool ok = i != 0 && i != n - 8 && i != n - 1;
        CHECK(valid[i] == ok && !std::memcmp(ref.data() + mo[i], ok ? pt.data() + mo[i] : zero.data(), size),
              "GCM batch validity, plaintext or rejected-record wipe");
    }
    return true;
}

static bool test_gcm_uneven_partitions() {
    if (!BackendSelector::is_available(BackendSelector::primary_gpu_backend())) return true;
    // On the 36-SM GPU this spans 288 warps with one or two whole
    // tiles each. Both the AAD and the body end on a partial block.
    const size_t bytes = 289u * 16384u + 37u;
    uint8_t key[16] = {7}, iv[12] = {8}, tag[16], expected[16];
    std::vector<uint8_t> aad(16384u + 19u), pt(bytes), ref(bytes), ct(bytes), rt(bytes);
    for (size_t i = 0; i < bytes; ++i) pt[i] = uint8_t(i * 17 + (i >> 13));
    for (size_t i = 0; i < aad.size(); ++i) aad[i] = uint8_t(i * 23 + (i >> 7));
    CHECK(sm4::sm4_gcm_encrypt_cpu(key, iv, sizeof iv, aad.data(), aad.size(), pt.data(),
                                   ref.data(), bytes, expected) == Status::Ok, "GCM reference");
    CHECK(sm4::sm4_gcm_encrypt_cuda(key, iv, sizeof iv, aad.data(), aad.size(), pt.data(),
                                    ct.data(), bytes, tag), "GCM uneven encrypt");
    CHECK(ct == ref && std::memcmp(tag, expected, sizeof tag) == 0, "GCM uneven ciphertext/tag");
    CHECK(sm4::sm4_gcm_decrypt_cuda(key, iv, sizeof iv, aad.data(), aad.size(), ct.data(),
                                    rt.data(), bytes, tag) && rt == pt, "GCM uneven decrypt");
    aad.back() ^= 1u;
    CHECK(!sm4::sm4_gcm_decrypt_cuda(key, iv, sizeof iv, aad.data(), aad.size(), ct.data(),
                                     rt.data(), bytes, tag), "GCM reject modified AAD tail");

    // A non-96-bit IV derives the initial counter via GHASH. Exercise
    // different starting positions of the 32 bitsliced counter planes.
    uint8_t long_iv[16] = {9};
    constexpr size_t tile_bytes = 1024u * 16u;
    for (unsigned i = 0; i < 32; ++i) {
        long_iv[15] = uint8_t(i);
        CHECK(sm4::sm4_gcm_encrypt_cpu(key, long_iv, sizeof long_iv, nullptr, 0, pt.data(),
                                       ref.data(), tile_bytes, expected) == Status::Ok, "GCM counter reference");
        CHECK(sm4::sm4_gcm_encrypt_cuda(key, long_iv, sizeof long_iv, nullptr, 0, pt.data(),
                                        ct.data(), tile_bytes, tag), "GCM counter offsets");
        CHECK(std::memcmp(ct.data(), ref.data(), tile_bytes) == 0 &&
              std::memcmp(tag, expected, sizeof tag) == 0, "GCM counter carry mismatch");
    }
    return true;
}
#endif

#ifdef GUOMI_ENABLE_SM2
static bool test_sm2_der_integer_boundaries() {
    // 00 80 encodes a 31-byte magnitude with a required sign octet.
    // 7f and 80 start 32-byte magnitudes without and with a sign octet.
    for (uint8_t r : {0x00u, 0x7fu, 0x80u}) {
        for (uint8_t s : {0x00u, 0x7fu, 0x80u}) {
            uint8_t raw[64];
            for (size_t i = 0; i < sizeof(raw); ++i) raw[i] = static_cast<uint8_t>(i + 1);
            raw[0] = r;
            raw[32] = s;
            raw[1] = raw[33] = 0x80u;
            std::vector<uint8_t> der{0x30u, 0u};
            for (size_t off : {0u, 32u}) {
                der.push_back(0x02u);
                der.push_back(raw[off] == 0x80u ? 33u : 32u);
                if (raw[off] == 0x80u) der.push_back(0u);
                der.insert(der.end(), raw + off, raw + off + 32);
            }
            der[1] = static_cast<uint8_t>(der.size() - 2);

            const std::vector<uint8_t> untouched(80, 0xa5u);
            auto buf = untouched;
            size_t len = der.size() - 1;
            CHECK(!sm2::sig_raw_to_der_cpu(raw, buf.data(), &len) && len == der.size() && buf == untouched,
                  "SM2 short DER buffer must report the exact size and remain unchanged");
            for (size_t shift : {0u, 7u}) {
                std::memcpy(buf.data(), raw, sizeof(raw));
                len = der.size();
                CHECK(sm2::sig_raw_to_der_cpu(buf.data(), buf.data() + shift, &len) && len == der.size() &&
                      std::memcmp(buf.data() + shift, der.data(), len) == 0, "SM2 overlapping DER encode");
                CHECK(sm2::sig_der_to_raw_cpu(buf.data() + shift, len, buf.data() + 2 * shift) &&
                      std::memcmp(buf.data() + 2 * shift, raw, sizeof(raw)) == 0, "SM2 overlapping DER decode");
            }

            // Reject a nonzero 33rd magnitude byte, even when its sign is positive.
            buf = untouched;
            if (s == 0x80u) {
                der[der.size() - 33] = 1u;
                CHECK(!sm2::sig_der_to_raw_cpu(der.data(), der.size(), buf.data()) && buf == untouched,
                      "SM2 oversized DER magnitude must leave raw output unchanged");
                der[der.size() - 33] = 0u;
            }
            // Invalidate s after a valid r by making s negative or its padding redundant.
            const size_t magnitude = s == 0u ? 31u : 32u;
            der[der.size() - magnitude] = s == 0x7fu ? 0x80u : 0x7fu;
            CHECK(!sm2::sig_der_to_raw_cpu(der.data(), der.size(), buf.data()) && buf == untouched,
                  "SM2 malformed 32/33-byte INTEGER must leave raw output unchanged");
        }
    }
    return true;
}
#endif

#if defined(GUOMI_ENABLE_SM2) && defined(GUOMI_HAS_ACCELERATOR)
static bool test_sm2_sign_batch_boundary() {
    if (!BackendSelector::is_available(BackendSelector::primary_gpu_backend())) return true;

    // Exercise both inversion and host sampling thresholds, with partial tails.
    constexpr size_t max_count = 2049;
    const uint8_t invalid_keys[2][32] = {
        {},
        {0xFF,0xFF,0xFF,0xFE,0xFF,0xFF,0xFF,0xFF,0xFF,0xFF,0xFF,0xFF,0xFF,0xFF,0xFF,0xFF,
         0x72,0x03,0xDF,0x6B,0x21,0xC6,0x05,0x2B,0x53,0xBB,0xF4,0x09,0x39,0xD5,0x41,0x22} // n - 1
    };
    GpuWorkspace ws;
    std::vector<uint8_t> priv(max_count * 32), pub(max_count * 64);
    for (size_t i = 0; i < max_count; ++i) {
        priv[i * 32 + 30] = uint8_t((i + 1) >> 8);
        priv[i * 32 + 31] = uint8_t(i + 1);
    }
    // Exercise the upper comb alone and the highest bit alongside a low bit.
    priv[29] = 1u;
    priv[31] = 0u;
    priv[32] = 0x80u;
    const auto original = priv;
    CHECK(sm2::pubkey_from_privkey(ws, priv.data(), pub.data(), max_count) == Status::Ok, "SM2 boundary public keys");
    const auto* id = reinterpret_cast<const uint8_t*>(sm2::DEFAULT_ID);
    const uint8_t msg[] = {1, 2, 3};
    std::vector<size_t> off(max_count, 0), ilen(max_count, std::strlen(sm2::DEFAULT_ID)), mlen(max_count, sizeof msg);
    for (size_t n : {511u, 512u, 513u, 2047u, 2048u, 2049u}) {
        const std::vector<uint8_t> untouched(n * 64, 0xA5u);
        auto sigs = untouched;
        auto sign = [&]() {
            return sm2::sign_messages_batch(ws, priv.data(), pub.data(), id, off.data(), ilen.data(),
                                             msg, off.data(), mlen.data(), sigs.data(), n);
        };
        for (const auto& bad : invalid_keys) {
            std::memcpy(priv.data() + (n - 1) * 32, bad, sizeof bad);
            const auto mixed = priv;
            CHECK(sign() == Status::InvalidArg, "SM2 must reject a single invalid signing key");
            CHECK(sigs == untouched && priv == mixed, "SM2 rejected batch changed output or private keys");
        }
        priv = original;
        CHECK(sign() == Status::Ok, "SM2 signing must recover on the same workspace");
        CHECK(priv == original, "SM2 signing changed host private keys");
        std::vector<uint8_t> valid(n);
        CHECK(sm2::verify_messages_batch(ws, pub.data(), id, off.data(), ilen.data(), msg, off.data(),
                                          mlen.data(), sigs.data(), valid.data(), n) == Status::Ok, "SM2 boundary verify");
        for (uint8_t v : valid) CHECK(v == 1u, "SM2 boundary signature failed verification");
        std::vector<uint8_t> digests(n * 32, 0x42u);
        CHECK(sm2::sign_digests_batch_cuda(priv.data(), digests.data(), sigs.data(), n),
              "SM2 digest boundary signing");
        std::fill(valid.begin(), valid.end(), 0u);
        CHECK(sm2::verify_digests_batch_cuda(pub.data(), digests.data(), sigs.data(), valid.data(), n),
              "SM2 digest boundary verify");
        for (uint8_t v : valid) CHECK(v == 1u, "SM2 digest signature failed verification");
        CHECK(priv == original, "SM2 digest signing changed host private keys");
    }

    // ZA includes 2 bytes of ENTL and 192 bytes of curve/public-key data.
    // The message digest starts with the 32-byte ZA. Straddle both the
    // 56-byte padding cutoff and the 64-byte block boundary in a single warp.
    const std::vector<size_t> id_sizes{0, 1, 13, 16, 53, 54, 55, 61, 62, 63, 64, 65, 126, 8191};
    const std::vector<size_t> msg_sizes{0, 1, 23, 24, 25, 31, 32, 33, 63, 64, 65, 95, 96, 129};
    const size_t count = id_sizes.size();
    std::vector<uint8_t> data(8191), sigs(count * 64), digests(count * 32), valid(count);
    for (size_t i = 0; i < data.size(); ++i) data[i] = static_cast<uint8_t>(i * 7u + 3u);
    CHECK(sm2::sign_messages_batch(ws, priv.data(), pub.data(), data.data(), off.data(), id_sizes.data(),
                                   data.data(), off.data(), msg_sizes.data(), sigs.data(), count) == Status::Ok,
          "SM2 sign across SM3 block boundaries");
    for (size_t i = 0; i < count; ++i) {
        CHECK(sm2::compute_msg_digest_cpu_checked(pub.data() + 64 * i, data.data(), id_sizes[i],
                                                  data.data(), msg_sizes[i], digests.data() + 32 * i),
              "SM2 CPU digest at block boundary");
    }
    CHECK(sm2::verify_digests_batch_cuda(pub.data(), digests.data(), sigs.data(), valid.data(), count),
          "SM2 verify GPU signatures against CPU digests");
    for (uint8_t v : valid) CHECK(v == 1u, "SM2 block boundary digest mismatch");
    return true;
}

static bool test_sm2_verify_batch_boundaries() {
    if (!BackendSelector::is_available(BackendSelector::primary_gpu_backend())) return true;
    const auto backend = BackendSelector::primary_gpu_backend();
    const int sms = BackendSelector::query_device(backend).sm_count;
    CHECK(sms > 0, "SM2 verification device geometry");
    const size_t tile = backend == BackendType::Cann ? 512 : 128;
    const size_t wave = tile * static_cast<size_t>(sms);
    const size_t count = wave + 1;
    GpuWorkspace ws;
    std::vector<uint8_t> priv(32 * count), pub(64 * count), sig(64 * count), digests(32 * count);
    std::vector<uint8_t> ids, msgs(64 * count);
    std::vector<size_t> io(count), il(count), mo(count), ml(count, 64);
    for (size_t i = 0; i < count; ++i) {
        priv[32 * i + 30] = static_cast<uint8_t>((i + 1) >> 8);
        priv[32 * i + 31] = static_cast<uint8_t>(i + 1);
        io[i] = ids.size();
        il[i] = (i & 1u) ? 13u : 16u;
        ids.insert(ids.end(), il[i], static_cast<uint8_t>(i));
        mo[i] = 64 * i;
        msgs[mo[i]] = static_cast<uint8_t>(i + 1);
    }
    CHECK(sm2::pubkey_from_privkey(ws, priv.data(), pub.data(), count) == Status::Ok,
          "SM2 verification boundary public keys");
    CHECK(sm2::sign_messages_batch(ws, priv.data(), pub.data(), ids.data(), io.data(), il.data(),
                                   msgs.data(), mo.data(), ml.data(), sig.data(), count) == Status::Ok,
          "SM2 packed IDs and fixed-length message signing");
    for (size_t i = 0; i < count; ++i) {
        CHECK(sm2::compute_msg_digest_cpu_checked(pub.data() + i * 64, ids.data() + io[i], il[i],
                                                  msgs.data() + mo[i], ml[i], digests.data() + i * 32),
              "SM2 CPU reference digest for packed spans");
    }

    // Force both descriptors back to independent offset and length arrays.
    // Empty entries must ignore their offsets, including the final entry.
    {
        auto sparse_ids = io, sparse_msgs = mo, id_sizes = il, msg_sizes = ml;
        sparse_ids[2] = io[0];
        sparse_msgs[1] = mo[0];
        sparse_ids.back() = sparse_msgs.back() = SIZE_MAX;
        id_sizes.back() = msg_sizes.back() = 0;
        std::vector<uint8_t> flags(count);
        CHECK(sm2::verify_messages_batch(ws, pub.data(), ids.data(), sparse_ids.data(), id_sizes.data(),
                                         msgs.data(), sparse_msgs.data(), msg_sizes.data(), sig.data(),
                                         flags.data(), count) == Status::Ok, "SM2 irregular spans");
        for (size_t i = 0; i < count; ++i)
            CHECK(flags[i] == (i != 1 && i != 2 && i + 1 != count), "SM2 span fallback bitmap");
    }

    // Invalid r, invalid s, off-curve key and a changed message span different
    // warp and tile boundaries. Keep a valid final item in the partial tile.
    std::vector<uint8_t> expected(count, 1u), valid(count);
    // Keep the input addresses unchanged. A new key in one slot must
    // invalidate the old multiplication table without affecting neighbors.
    for (int pass = 0; pass < 8; ++pass) {
        if (pass == 2 || pass == 5) {
            for (size_t j = 0; j < 64; ++j) std::swap(pub[j], pub[64 + j]);
        }
        CHECK(sm2::verify_digests_batch_cuda(pub.data(), digests.data(), sig.data(), valid.data(), tile),
              "SM2 repeated and replaced public keys");
        for (size_t i = 0; i < tile; ++i)
            CHECK(valid[i] == (i >= 2 || pass < 2 || pass >= 5), "SM2 stale public key");
    }
    std::memset(sig.data() + 31 * 64, 0, 32);
    std::memset(sig.data() + 32 * 64 + 32, 0, 32);
    std::memset(pub.data() + (tile - 2) * 64, 0, 64);
    msgs[mo[wave - 1]] ^= 1u;
    digests[(wave - 1) * 32] ^= 1u;
    expected[31] = expected[32] = expected[tile - 2] = expected[wave - 1] = 0u;
    for (size_t n : {size_t(1), tile - 1, tile, tile + 1, wave - 1, wave, wave + 1}) {
        std::fill(valid.begin(), valid.end(), 0xffu);
        CHECK(sm2::verify_digests_batch_cuda(pub.data(), digests.data(), sig.data(), valid.data(), n),
              "SM2 digest verify at tile and wave boundaries");
        CHECK(std::equal(valid.begin(), valid.begin() + n, expected.begin()),
              "SM2 digest verify returned an incorrect bitmap");
        std::fill(valid.begin(), valid.end(), 0xffu);
        CHECK(sm2::verify_messages_batch(ws, pub.data(), ids.data(), io.data(), il.data(), msgs.data(),
                                         mo.data(), ml.data(), sig.data(), valid.data(), n) == Status::Ok,
              "SM2 message verify at tile and wave boundaries");
        CHECK(std::equal(valid.begin(), valid.begin() + n, expected.begin()),
              "SM2 message verify returned an incorrect bitmap");
    }
    return true;
}

#endif

#if defined(GUOMI_ENABLE_SM2) && defined(GUOMI_HAS_ACCELERATOR)
static bool test_sm2_der_bitmap_and_async() {
    if (!BackendSelector::is_available(BackendSelector::primary_gpu_backend())) return true;

    const size_t N = 16;
    std::vector<uint8_t> priv(N * 32, 0u), pub(N * 64, 0u), sigs(N * 64, 0u);
    for (size_t i = 0; i < N; ++i) {
        priv[i * 32 + 31] = (uint8_t)(i + 7u);
        priv[i * 32 + 15] = (uint8_t)(0x40u + i);
    }

    GpuWorkspace ws;
    CHECK(sm2::pubkey_from_privkey(ws, priv.data(), pub.data(), N) == Status::Ok, "SM2 pubkey_from_privkey");

    std::vector<uint8_t> ids, msgs;
    std::vector<size_t> ioff(N), ilen(N), moff(N), mlen(N);
    const char* id_str = sm2::DEFAULT_ID;
    size_t id_l = std::strlen(id_str);
    for (size_t i = 0; i < N; ++i) {
        ioff[i] = ids.size();
        ilen[i] = id_l;
        ids.insert(ids.end(), id_str, id_str + id_l);

        std::string m = "OpenSMX v13.0 DER-to-bitmap test message #" + std::to_string(i);
        moff[i] = msgs.size();
        mlen[i] = m.size();
        msgs.insert(msgs.end(), m.begin(), m.end());
    }

    const size_t last = SIZE_MAX - 1, one = 1;
    CHECK(sm2::sign_messages_batch(ws, priv.data(), pub.data(), ids.data(), &last, &one,
                                   msgs.data(), moff.data(), mlen.data(), sigs.data(), 1)
              == Status::Overflow, "SM2 reject combined arena overflow");
    CHECK(sm2::sign_messages_batch(ws, priv.data(), pub.data(),
                                   ids.data(), ioff.data(), ilen.data(),
                                   msgs.data(), moff.data(), mlen.data(),
                                   sigs.data(), N) == Status::Ok, "SM2 sign_messages_batch");

    // Async raw verify
    std::vector<uint8_t> valid(N, 0u);
    CHECK(sm2::verify_messages_batch_async(ws, pub.data(), ids.data(), &last, &one,
                                           msgs.data(), moff.data(), mlen.data(),
                                           sigs.data(), valid.data(), 1)
              == Status::Overflow, "SM2 verify reject combined arena overflow");
    CHECK(sm2::verify_messages_batch_async(ws, pub.data(),
                                           ids.data(), ioff.data(), ilen.data(),
                                           msgs.data(), moff.data(), mlen.data(),
                                           sigs.data(), valid.data(), N) == Status::Ok, "SM2 async verify");
    CHECK(ws.synchronize() == Status::Ok, "SM2 async verify sync");
    for (size_t i = 0; i < N; ++i) CHECK(valid[i] == 1u, "SM2 valid sig must pass");

    // Build mixed DER batch:
    //   [0..7]   valid DER signatures                       -> VerifyCode::Valid (1)
    //   [8..11]  valid DER encoding of tampered signature   -> VerifyCode::InvalidSig (0)
    //   [12..15] malformed DER encodings                    -> VerifyCode::InvalidDer (2)
    std::vector<uint8_t> ders;
    std::vector<size_t> doff(N), dlen(N);
    const uint8_t bad_der_0[] = {0x30, 0x06, 0x02, 0x01, 0x80, 0x02, 0x01, 0x01}; // negative r
    const uint8_t bad_der_1[] = {0x30, 0x07, 0x02, 0x02, 0x00, 0x01, 0x02, 0x01, 0x01}; // non-minimal pad
    const uint8_t bad_der_2[] = {0x30, 0x06, 0x02, 0x01, 0x00, 0x02, 0x01, 0x01}; // zero r
    const uint8_t bad_der_3[] = {0x30, 0x10, 0x02, 0x01, 0x01}; // truncated

    for (size_t i = 0; i < N; ++i) {
        doff[i] = ders.size();
        if (i < 12) {
            uint8_t raw[64];
            std::memcpy(raw, sigs.data() + i * 64, 64);
            if (i >= 8) raw[31] ^= 0x01u; // tamper r
            uint8_t der_buf[80];
            size_t dl = sizeof(der_buf);
            CHECK(sm2::sig_raw_to_der_cpu(raw, der_buf, &dl), "sig_raw_to_der_cpu");
            dlen[i] = dl;
            ders.insert(ders.end(), der_buf, der_buf + dl);
        } else {
            const uint8_t* ptr = (i == 12) ? bad_der_0 : (i == 13) ? bad_der_1 : (i == 14) ? bad_der_2 : bad_der_3;
            size_t dl = (i == 12) ? sizeof(bad_der_0) : (i == 13) ? sizeof(bad_der_1) : (i == 14) ? sizeof(bad_der_2) : sizeof(bad_der_3);
            dlen[i] = dl;
            ders.insert(ders.end(), ptr, ptr + dl);
        }
    }

    std::vector<uint8_t> codes(N, 0xFFu);
    CHECK(sm2::verify_der_messages_batch(ws, pub.data(),
                                         ids.data(), ioff.data(), ilen.data(),
                                         msgs.data(), moff.data(), mlen.data(),
                                         ders.data(), doff.data(), dlen.data(),
                                         codes.data(), N) == Status::Ok,
          "SM2 DER-to-bitmap must NOT abort on malformed DER items");

    for (size_t i = 0; i < 8; ++i)  CHECK(codes[i] == (uint8_t)VerifyCode::Valid,      "expected VerifyCode::Valid");
    for (size_t i = 8; i < 12; ++i) CHECK(codes[i] == (uint8_t)VerifyCode::InvalidSig, "expected VerifyCode::InvalidSig");
    for (size_t i = 12; i < 16; ++i) CHECK(codes[i] == (uint8_t)VerifyCode::InvalidDer, "expected VerifyCode::InvalidDer");

    // Batch where ALL items have malformed DER -> still returns Status::Ok with all InvalidDer!
    std::vector<size_t> all_bad_off(4), all_bad_len(4);
    for (size_t i = 0; i < 4; ++i) { all_bad_off[i] = doff[12 + i]; all_bad_len[i] = dlen[12 + i]; }
    std::vector<uint8_t> codes4(4, 0xFFu);
    CHECK(sm2::verify_der_messages_batch(ws, pub.data(),
                                         ids.data(), ioff.data(), ilen.data(),
                                         msgs.data(), moff.data(), mlen.data(),
                                         ders.data(), all_bad_off.data(), all_bad_len.data(),
                                         codes4.data(), 4) == Status::Ok,
          "all-InvalidDer batch must still return Status::Ok");
    for (size_t i = 0; i < 4; ++i) CHECK(codes4[i] == (uint8_t)VerifyCode::InvalidDer, "expected all InvalidDer");

    // Batch-level error separation + clean recovery on same workspace
    CHECK(sm2::verify_der_messages_batch(ws, nullptr, ids.data(), ioff.data(), ilen.data(),
                                         msgs.data(), moff.data(), mlen.data(),
                                         ders.data(), doff.data(), dlen.data(),
                                         codes.data(), N) == Status::InvalidArg,
          "null pubkeys64 must return InvalidArgument");
    CHECK(sm2::verify_der_messages_batch(ws, pub.data(),
                                         ids.data(), ioff.data(), ilen.data(),
                                         msgs.data(), moff.data(), mlen.data(),
                                         ders.data(), doff.data(), dlen.data(),
                                         codes.data(), N) == Status::Ok,
          "SM2 workspace must recover cleanly after batch-level error");

    std::printf("[v13 Test] SM2 DER-to-bitmap & async verify      : PASS\n");
    return true;
}
#endif

#if defined(GUOMI_ENABLE_SM9) && defined(GUOMI_HAS_ACCELERATOR)
static bool test_sm9_standalone_agreement() {
    if (!BackendSelector::is_available(BackendSelector::primary_gpu_backend())) return true;
    // Include a partially occupied block and a second KDF output block.
    constexpr size_t n = 33, klen = 37;
    const uint8_t ke[32] = {0x73, 0x29};
    uint8_t mpk[65];
    CHECK(sm9::sm9_ibe_master_pubkey_cuda(ke, mpk), "SM9 KA master key");
    std::vector<size_t> off(n), len(n, 5);
    std::vector<uint8_t> alice(n * 5), bob(n * 5), ra(n * 32), rb(n * 32);
    std::vector<uint8_t> da(n * 129), db(n * 129), point_a(n * 65), point_b(n * 65);
    std::vector<uint8_t> a(n * klen), b(n * klen);
    for (size_t i = 0; i < n; ++i) {
        off[i] = 5 * i;
        for (int j = 0; j < 5; ++j) {
            alice[off[i] + j] = uint8_t((i >> j) + j * 13);
            bob[off[i] + j] = uint8_t((i >> j) + j * 7 + 17);
        }
        for (int j = 0; j < 32; ++j) {
            ra[i * 32 + j] = uint8_t((i >> 3) + j * 29);
            rb[i * 32 + j] = uint8_t(i + j * 17);
        }
        ra[i * 32] = 7;
        rb[i * 32] = 0x1e;
        ra[i * 32 + 31] = rb[i * 32 + 31] = uint8_t(i);
    }
    CHECK(sm9::sm9_ka_keygen_batch_cuda(ke, alice.data(), off.data(), len.data(), da.data(), n), "KA key A");
    CHECK(sm9::sm9_ka_keygen_batch_cuda(ke, bob.data(), off.data(), len.data(), db.data(), n), "KA key B");
    CHECK(sm9::sm9_ka_msg_exchange_batch_cuda(mpk, bob.data(), off.data(), len.data(), ra.data(),
                                              point_a.data(), n), "KA point A");
    CHECK(sm9::sm9_ka_msg_exchange_batch_cuda(mpk, alice.data(), off.data(), len.data(), rb.data(),
                                              point_b.data(), n), "KA point B");
    // The first 1024 outputs must also match the general path used by
    // a 1025-item batch, including signed windows with a final carry.
    {
        constexpr size_t limit = 1024;
        std::vector<size_t> offsets(limit + 1), lengths(limit + 1);
        std::vector<uint8_t> scalars((limit + 1) * 32), general((limit + 1) * 65);
        for (size_t i = 0; i <= limit; ++i) {
            offsets[i] = off[i % n];
            lengths[i] = i % 6;
            auto p = scalars.data() + i * 32;
            std::memcpy(p, ra.data() + (i % n) * 32, 32);
            p[0] = i % 2 ? 0x80 : 0xb5;
            p[30] = uint8_t(i >> 8);
            p[31] = uint8_t(i);
        }
        auto exchange = [&](const uint8_t* pub, size_t count, std::vector<uint8_t>& result) {
            return sm9::sm9_ka_msg_exchange_batch_cuda(pub, bob.data(), offsets.data(), lengths.data(),
                                                       scalars.data(), result.data(), count);
        };
        CHECK(exchange(mpk, limit + 1, general), "KA general path reference");
        for (size_t count : {1u, 3u, 4u, 5u, 1023u, 1024u}) {
            std::vector<uint8_t> staged(count * 65);
            CHECK(exchange(mpk, count, staged) && std::equal(staged.begin(), staged.end(), general.begin()),
                  "KA staged point differs from general path");
        }
        const std::vector<uint8_t> sentinel(limit * 65, 0xa5);
        auto result = sentinel;
        uint8_t invalid[65] = {4};
        CHECK(!exchange(invalid, limit, result) && result == sentinel, "KA off-curve master");
        std::fill(invalid + 1, invalid + 33, 0xff);
        CHECK(!exchange(invalid, limit, result) && result == sentinel, "KA noncanonical master");
        for (uint8_t byte : {0, 255}) {
            std::fill_n(scalars.data() + (limit - 1) * 32, 32, byte);
            CHECK(!exchange(mpk, limit, result) && result == sentinel, "KA invalid tail scalar");
        }
    }
    auto derive = [&](bool initiator) {
        return sm9::sm9_ka_session_key_batch_cuda(initiator, mpk,
            (initiator ? da : db).data(), (initiator ? ra : rb).data(),
            (initiator ? point_a : point_b).data(), (initiator ? point_b : point_a).data(),
            (initiator ? alice : bob).data(), off.data(), len.data(),
            (initiator ? bob : alice).data(), off.data(), len.data(),
            klen, (initiator ? a : b).data(), n);
    };
    CHECK(derive(true) && derive(false) && a == b, "KA roles must agree on all keys");
#ifdef GUOMI_ENABLE_SM3
    // SM3 of all 33 session keys from the v14.1.0 serial path.
    const uint8_t reference[32] = {
        0xf4,0x37,0x9c,0x06,0x1f,0x31,0xd3,0x35,0x45,0xbb,0xb7,0x04,0x8e,0xca,0xa4,0x63,
        0xb0,0x30,0xa5,0x37,0x89,0x80,0xed,0x16,0x44,0x25,0x48,0xf5,0x60,0xf5,0xf4,0x02
    };
    uint8_t digest[32];
    sm3::sm3_cpu(a.data(), a.size(), digest);
    CHECK(std::memcmp(digest, reference, sizeof digest) == 0, "KA serial reference");
#endif
    const std::vector<uint8_t> untouched(n * klen, 0x55);
    a = untouched;
    point_b[65 * (n - 1)] = 0;
    CHECK(!derive(true) && a == untouched, "Invalid final peer point must reject the batch");
    point_b[65 * (n - 1)] = 4;
    da[129 * (n - 1)] = 0;
    CHECK(!derive(true) && a == untouched, "Invalid final private key must reject the batch");
    da[129 * (n - 1)] = 4;
    std::fill(ra.end() - 32, ra.end(), 0);
    CHECK(!derive(true) && a == untouched, "Invalid final scalar must reject the batch");
    return true;
}

// Standalone calls use production randomness. Replace the master points in
// place so a stale pairing keyed by the caller's address cannot pass.
static bool test_sm9_standalone_mpk_rotation() {
    if (!BackendSelector::is_available(BackendSelector::primary_gpu_backend())) return true;
    constexpr size_t n = 16;
    struct Public { uint8_t sign[129], enc[65]; } active{};
    struct Keys { Public pub; uint8_t ds[n * 65], de[n * 129]; } keys[2]{};
    uint8_t ids[n * 4]{}, msgs[n * 4]{};
    size_t off[n], len[n];
    for (size_t i = 0; i < n; ++i) {
        off[i] = 4 * i;
        len[i] = 4;
        ids[off[i]] = uint8_t(i + 1);
        msgs[off[i] + 3] = uint8_t(0x80 + i);
    }
    for (int k = 0; k < 2; ++k) {
        uint8_t ks[32] = {0x21, 0x34}, ke[32] = {0x36, 0x49};
        ks[31] = ke[31] = uint8_t(k + 1);
        CHECK(sm9::sm9_ibs_master_pubkey_cuda(ks, keys[k].pub.sign) &&
              sm9::sm9_ibs_keygen_batch_cuda(ks, ids, off, len, keys[k].ds, n), "IBS rotation keys");
        CHECK(sm9::sm9_ibe_master_pubkey_cuda(ke, keys[k].pub.enc) &&
              sm9::sm9_ibe_keygen_batch_cuda(ke, ids, off, len, keys[k].de, n), "IBE rotation keys");
    }

    CHECK(std::memcmp(keys[0].pub.sign, keys[1].pub.sign, sizeof active.sign) != 0 &&
          std::memcmp(keys[0].pub.enc, keys[1].pub.enc, sizeof active.enc) != 0,
          "SM9 rotation requires two distinct master keys per scheme");
    std::vector<uint8_t> h(n * 32), sig(n * 65), valid(n), ct(n * 65), enc(n * 32), dec(n * 32);
    auto verify = [&] {
        return sm9::sm9_ibs_verify_batch_cuda(active.sign, ids, off, len, msgs, off, len,
                                               h.data(), sig.data(), valid.data(), n);
    };
    auto encapsulate = [&] {
        return sm9::sm9_ibe_kem_encap_batch_cuda(active.enc, ids, off, len, 32, ct.data(), enc.data(), n);
    };
    for (int k : {0, 1, 0}) {
        active = keys[k].pub;
        auto sign = [&] {
            return sm9::sm9_ibs_sign_batch_cuda(active.sign, keys[k].ds, msgs, off, len, h.data(), sig.data(), n);
        };
        CHECK(sign() && verify() && std::count(valid.begin(), valid.end(), 1u) == n,
              "IBS signature failed after rotation");
        CHECK(encapsulate() &&
              sm9::sm9_ibe_kem_decap_batch_cuda(keys[k].de, ids, off, len, ct.data(), 32, dec.data(), n) &&
              dec == enc, "IBE key mismatch after rotation");
        active = keys[1 - k].pub;
        CHECK(verify() && std::count(valid.begin(), valid.end(), 0u) == n, "IBS wrong master accepted");

        if (k == 1) {
            // Keep the uncompressed prefix and X, but invalidate Y. The next
            // iteration must recover with A in the very same buffers.
            active = keys[k].pub;
            std::memset(active.sign + 65, 0, 64);
            std::memset(active.enc + 33, 0, 32);
            const auto prev_h = h, prev_sig = sig, prev_ct = ct, prev_enc = enc;
            std::fill(valid.begin(), valid.end(), 0xa5);
            CHECK(!sign() && h == prev_h && sig == prev_sig, "IBS bad master accepted or wrote signature");
            CHECK(!verify() && std::count(valid.begin(), valid.end(), 0xa5) == n,
                  "IBS bad master accepted or wrote bitmap");
            CHECK(!encapsulate() && ct == prev_ct && enc == prev_enc, "IBE bad master accepted or wrote key");
        }
    }
    std::printf("[v13 Test] SM9 standalone master key rotation: PASS\n");
    return true;
}

static bool test_sm9_workspace_mpk_cache() {
    if (!BackendSelector::is_available(BackendSelector::primary_gpu_backend())) return true;

    const uint8_t ksA[32] = {
        0x00,0x01,0x30,0xE7,0x84,0x59,0xD7,0x85,0x45,0xCB,0x54,0xC5,0x87,0xE0,0x2C,0xF4,
        0x80,0xCE,0x0B,0x66,0x34,0x0F,0x31,0x9F,0x34,0x8A,0x1D,0x5B,0x1F,0x2D,0xC5,0xF4
    };
    const uint8_t ksB[32] = {
        0x00,0x02,0x41,0xF8,0x95,0x6A,0xE8,0x96,0x56,0xDC,0x65,0xD6,0x98,0xF1,0x3D,0x05,
        0x91,0xDF,0x1C,0x77,0x45,0x10,0x42,0xA0,0x45,0x9B,0x2E,0x6C,0x20,0x3E,0xD6,0x05
    };
    uint8_t ppubsA[129], ppubsB[129];
    CHECK(sm9::sm9_ibs_master_pubkey_cuda(ksA, ppubsA), "SM9 IBS MPK A");
    CHECK(sm9::sm9_ibs_master_pubkey_cuda(ksB, ppubsB), "SM9 IBS MPK B");

    const size_t N = 16;
    std::vector<uint8_t> ids, msgs;
    std::vector<size_t> ioff(N), ilen(N), moff(N), mlen(N);
    for (size_t i = 0; i < N; ++i) {
        std::string id = "alice_" + std::to_string(i) + "@opensmx.org";
        ioff[i] = ids.size(); ilen[i] = id.size();
        ids.insert(ids.end(), id.begin(), id.end());
        std::string m = "SM9 workspace cache test payload #" + std::to_string(i);
        moff[i] = msgs.size(); mlen[i] = m.size();
        msgs.insert(msgs.end(), m.begin(), m.end());
    }

    std::vector<uint8_t> dsaA(N * 65), dsaB(N * 65);
    CHECK(sm9::sm9_ibs_keygen_batch_cuda(ksA, ids.data(), ioff.data(), ilen.data(), dsaA.data(), N), "SM9 keygen A");
    CHECK(sm9::sm9_ibs_keygen_batch_cuda(ksB, ids.data(), ioff.data(), ilen.data(), dsaB.data(), N), "SM9 keygen B");

    // Use identical test-only scalars to compare standalone preparation
    // with the workspace's device pairing, including a master key switch.
    {
        GpuWorkspace reference;
        std::vector<uint8_t> r(N * 32);
        for (size_t i = 0; i < N; ++i) r[32 * i + 31] = uint8_t(i + 1);
        for (size_t count : {size_t(1), N, N, size_t(1)}) {
            const auto* pub = count == 1 ? ppubsA : ppubsB;
            const auto* priv = count == 1 ? dsaA.data() : dsaB.data();
            std::vector<uint8_t> h(count * 32), s(count * 65), ref_h(h.size()), ref_s(s.size());
            auto sign = [&](const uint8_t* mpk) {
                return sm9::sm9_ibs_sign_batch_cuda(mpk, priv, msgs.data(), moff.data(), mlen.data(),
                                                     h.data(), s.data(), count, r.data());
            };
            CHECK(sm9::ibs_sign_batch(reference, pub, priv, msgs.data(), moff.data(), mlen.data(),
                                      ref_h.data(), ref_s.data(), count, r.data()) == Status::Ok,
                  "IBS device pairing reference");
            CHECK(sign(pub) && h == ref_h && s == ref_s, "IBS standalone signature differs");
            uint8_t bad_master[129] = {0x04};
            CHECK(!sign(bad_master) && h == ref_h && s == ref_s, "IBS invalid master changed output");
        }
    }

    // Compare the four-lane and one-lane paths across the batch threshold.
    // The first 1,024 records must match, including sparse and high-bit test scalars.
    {
        constexpr size_t count = 1024;
        std::vector<size_t> off(count + 1), len(count + 1);
        std::vector<uint8_t> r(32 * (count + 1), 0);
        for (size_t i = 0; i <= count; ++i) {
            off[i] = ioff[i % N];
            len[i] = ilen[i % N];
            r[32 * i] = i % 2 ? 0x80 : 0;
            r[32 * i + 30] = uint8_t(i >> 8);
            r[32 * i + 31] = uint8_t(i | 1u);
        }
        std::vector<uint8_t> ds(65 * (count + 1)), h(32 * (count + 1)), sig(ds.size());
        auto sign = [&](size_t batch) {
            return sm9::sm9_ibs_keygen_batch_cuda(ksA, ids.data(), off.data(), len.data(), ds.data(), batch) &&
                   sm9::sm9_ibs_sign_batch_cuda(ppubsA, ds.data(), ids.data(), off.data(), len.data(),
                                                h.data(), sig.data(), batch, r.data());
        };
        CHECK(sign(count + 1), "IBS one-lane reference");
        const auto ds_ref = ds, h_ref = h, sig_ref = sig;
        std::fill_n(ds.begin(), 65 * count, 0);
        std::fill_n(h.begin(), 32 * count, 0);
        std::fill_n(sig.begin(), 65 * count, 0);
        CHECK(sign(count) && ds == ds_ref && h == h_ref && sig == sig_ref, "IBS group boundary");
        // Check both sides of a 30-pair block boundary. Rejected slots
        // must leave the rest of the verification bitmap intact.
        auto damaged = sig;
        damaged[29 * 65] = 0;
        damaged[30 * 65] = 0;
        for (size_t batch : {size_t(29), size_t(30), size_t(31), count, count + 1}) {
            std::vector<uint8_t> flags(batch, 0xff);
            CHECK(sm9::sm9_ibs_verify_batch_cuda(ppubsA, ids.data(), off.data(), len.data(),
                                                 ids.data(), off.data(), len.data(), h.data(),
                                                 damaged.data(), flags.data(), batch), "IBS mixed batch");
            for (size_t i = 0; i < batch; ++i)
                CHECK(flags[i] == (i != 29 && i != 30), "IBS incorrect rejection bitmap");
        }
        std::fill(r.end() - 64, r.end() - 32, 0);
        CHECK(!sign(count) && h == h_ref && sig == sig_ref, "IBS invalid tail scalar changed output");
    }

    GpuWorkspace ws;
    std::vector<uint8_t> hA(N * 32), sA(N * 65), vA(N, 0u);
    CHECK(sm9::ibs_sign_batch(ws, ppubsA, dsaA.data(), msgs.data(), moff.data(), mlen.data(), hA.data(), sA.data(), N) == Status::Ok,
          "SM9 IBS sign A");
    auto st1 = ws.stats();
    CHECK(st1.sm9_mpk_cache_misses == 1u && st1.sm9_mpk_cache_hits == 0u, "first ppubsA must miss MPK cache once");

    // Standalone verification also consumes the workspace's signatures.
    for (size_t count : {size_t(1), N}) {
        auto sig = sA;
        auto verify = [&]() {
            return sm9::sm9_ibs_verify_batch_cuda(ppubsA, ids.data(), ioff.data(), ilen.data(),
                msgs.data(), moff.data(), mlen.data(), hA.data(), sig.data(), vA.data(), count);
        };
        CHECK(verify() && std::count(vA.begin(), vA.begin() + count, 1u) == (int)count,
              "Standalone IBS verification");
        sig[(count - 1) * 65] = 0;
        CHECK(verify() && vA[count - 1] == 0u && std::count(vA.begin(), vA.begin() + count, 0u) == 1,
              "Reject only the invalid IBS signature");
    }

    // MACA and CANN build the P2 table on the first verification of each
    // master key, which counts as one miss. CUDA has no per-key P2 table.
    const auto backend = BackendSelector::primary_gpu_backend();
    const size_t p2_miss = (backend == BackendType::Maca || backend == BackendType::Cann) ? 1u : 0u;
    const size_t verify_hit = 1u - p2_miss;
    CHECK(sm9::ibs_verify_batch(ws, ppubsA, ids.data(), ioff.data(), ilen.data(),
                                msgs.data(), moff.data(), mlen.data(),
                                hA.data(), sA.data(), vA.data(), N) == Status::Ok, "SM9 IBS verify A #1");
    for (size_t i = 0; i < N; ++i) CHECK(vA[i] == 1u, "SM9 IBS verify A #1 valid");

    auto st_after_v1 = ws.stats();
    CHECK(st_after_v1.sm9_mpk_cache_hits == st1.sm9_mpk_cache_hits + verify_hit &&
          st_after_v1.sm9_mpk_cache_misses == st1.sm9_mpk_cache_misses + p2_miss,
          "unexpected MPK cache counters on first verification after signing");
    std::fill(vA.begin(), vA.end(), 0u);
    CHECK(sm9::ibs_verify_batch_async(ws, ppubsA, ids.data(), ioff.data(), ilen.data(),
                                      msgs.data(), moff.data(), mlen.data(),
                                      hA.data(), sA.data(), vA.data(), N) == Status::Ok, "SM9 IBS async verify A");
    CHECK(ws.synchronize() == Status::Ok, "SM9 IBS async sync");
    for (size_t i = 0; i < N; ++i) CHECK(vA[i] == 1u, "SM9 IBS async verify A valid");

    // Sign A again must also HIT cached ppubsA gt_tbl!
    CHECK(sm9::ibs_sign_batch(ws, ppubsA, dsaA.data(), msgs.data(), moff.data(), mlen.data(), hA.data(), sA.data(), N) == Status::Ok,
          "SM9 IBS sign A #2 (cached)");
    auto st2 = ws.stats();
    CHECK(st2.sm9_mpk_cache_misses == st_after_v1.sm9_mpk_cache_misses &&
          st2.sm9_mpk_cache_hits == st_after_v1.sm9_mpk_cache_hits + 2u,
          "ppubsA reuse must hit cache twice without additional misses");

    // Switch master key to B -> must miss and NOT return stale A results!
    std::vector<uint8_t> hB(N * 32), sB(N * 65), vB(N, 0u), vWrong(N, 1u);
    CHECK(sm9::ibs_sign_batch(ws, ppubsB, dsaB.data(), msgs.data(), moff.data(), mlen.data(), hB.data(), sB.data(), N) == Status::Ok,
          "SM9 IBS sign B");
    CHECK(sm9::ibs_verify_batch(ws, ppubsB, ids.data(), ioff.data(), ilen.data(),
                                msgs.data(), moff.data(), mlen.data(),
                                hB.data(), sB.data(), vB.data(), N) == Status::Ok, "SM9 IBS verify B");
    auto st_b_warm = ws.stats();
    CHECK(st_b_warm.sm9_mpk_cache_misses == st2.sm9_mpk_cache_misses + 1u + p2_miss &&
          st_b_warm.sm9_mpk_cache_hits == st2.sm9_mpk_cache_hits + verify_hit,
          "unexpected MPK cache counters after switching to B");
    CHECK(sm9::ibs_verify_batch(ws, ppubsB, ids.data(), ioff.data(), ilen.data(),
                                msgs.data(), moff.data(), mlen.data(),
                                hA.data(), sA.data(), vWrong.data(), N) == Status::Ok, "SM9 cross-key verify");
    for (size_t i = 0; i < N; ++i) {
        CHECK(vB[i] == 1u, "SM9 B sig under B must pass");
        CHECK(vWrong[i] == 0u, "SM9 A sig under B must fail");
    }
    auto st3 = ws.stats();
    CHECK(st3.sm9_mpk_cache_misses == st_b_warm.sm9_mpk_cache_misses &&
          st3.sm9_mpk_cache_hits == st_b_warm.sm9_mpk_cache_hits + 1u,
          "key switch must refresh cache then hit on subsequent verify");

    // IBE KEM encap/decap workspace + ppube65 cache check
    const uint8_t ke[32] = {
        0x00,0x01,0xED,0xEE,0x37,0x78,0xF4,0x41,0xF8,0xDE,0xA3,0xD9,0xFA,0x0A,0xCC,0x4E,
        0x07,0xEE,0x36,0xC9,0x3F,0x9A,0x08,0x61,0x8A,0xF4,0xAD,0x85,0xCE,0xDE,0x1C,0x22
    };
    uint8_t ppube[65];
    CHECK(sm9::sm9_ibe_master_pubkey_cuda(ke, ppube), "SM9 IBE MPK");
    std::vector<uint8_t> deb(N * 129), c65(N * 65), k_enc(N * 32), k_dec(N * 32);
    CHECK(sm9::sm9_ibe_keygen_batch_cuda(ke, ids.data(), ioff.data(), ilen.data(), deb.data(), N), "SM9 IBE keygen");

#ifdef GUOMI_ENABLE_SM3
    // SM3 of the 16 encoded keys in ID order, recorded with the v14 baseline (064b05e).
    {
        const uint8_t expected_ibs[32] = {
            0x8c,0x87,0x3e,0x9d,0xd1,0xf4,0x9c,0xe6,0x91,0xfd,0x1d,0x5e,0xb0,0xe0,0x4c,0x8d,
            0xee,0xb7,0x55,0x64,0xac,0x7d,0xd4,0xa8,0x7a,0x39,0xc7,0x3f,0x89,0x4e,0x4c,0xf7
        };
        const uint8_t expected_ibe[32] = {
            0x37,0x36,0x36,0x07,0x8b,0x01,0x3a,0xeb,0x2c,0x1d,0xa7,0x03,0xf2,0x0f,0x75,0xbd,
            0x16,0xb8,0x08,0x72,0xb9,0xb0,0x24,0x9d,0xc1,0x93,0xbe,0x23,0x6a,0xc3,0x94,0xbb
        };
        uint8_t digest[32];
        sm3::sm3_cpu(dsaA.data(), dsaA.size(), digest);
        CHECK(std::memcmp(digest, expected_ibs, sizeof digest) == 0, "SM9 IBS keygen baseline digest");
        sm3::sm3_cpu(deb.data(), deb.size(), digest);
        CHECK(std::memcmp(digest, expected_ibe, sizeof digest) == 0, "SM9 IBE keygen baseline digest");
    }
#endif

    // Both halves of a 32-item batch must reproduce the original 16 keys in order.
    {
        std::vector<size_t> off(ioff), len(ilen);
        off.insert(off.end(), ioff.begin(), ioff.end());
        len.insert(len.end(), ilen.begin(), ilen.end());
        std::vector<uint8_t> ibs(2 * N * 65), ibe(2 * N * 129);
        CHECK(sm9::sm9_ibs_keygen_batch_cuda(ksA, ids.data(), off.data(), len.data(), ibs.data(), 2 * N),
              "SM9 IBS P1 window keygen");
        CHECK(sm9::sm9_ibe_keygen_batch_cuda(ke, ids.data(), off.data(), len.data(), ibe.data(), 2 * N),
              "SM9 IBE P2 window keygen");
        for (size_t i = 0; i < 2; ++i) {
            CHECK(std::memcmp(ibs.data() + i * dsaA.size(), dsaA.data(), dsaA.size()) == 0,
                  "SM9 IBS keygen must preserve the repeated batch");
            CHECK(std::memcmp(ibe.data() + i * deb.size(), deb.data(), deb.size()) == 0,
                  "SM9 IBE keygen must preserve the repeated batch");
        }
    }

    CHECK(sm9::ibe_kem_encap_batch(ws, ppube, ids.data(), ioff.data(), ilen.data(), 32, c65.data(), k_enc.data(), N) == Status::Ok,
          "SM9 IBE encap #1");
    auto st_ibe1 = ws.stats();
    CHECK(sm9::ibe_kem_encap_batch(ws, ppube, ids.data(), ioff.data(), ilen.data(), 32, c65.data(), k_enc.data(), N) == Status::Ok,
          "SM9 IBE encap #2 (cached ppube)");
    CHECK(sm9::ibe_kem_decap_batch(ws, deb.data(), ids.data(), ioff.data(), ilen.data(), c65.data(), 32, k_dec.data(), N) == Status::Ok,
          "SM9 IBE decap");
    CHECK(std::memcmp(k_enc.data(), k_dec.data(), N * 32) == 0, "SM9 IBE KEM key mismatch");

    auto st4 = ws.stats();
    CHECK(st4.sm9_mpk_cache_misses == st_ibe1.sm9_mpk_cache_misses &&
          st4.sm9_mpk_cache_hits == st_ibe1.sm9_mpk_cache_hits + 1u,
          "IBE ppube65 second encap must hit cache");

    // Compare the staged standalone path with the cached workspace using
    // identical test-only scalars, then reject malformed inputs atomically.
    std::vector<uint8_t> scalars(N * 32), c_ref(N * 65), k_ref(N * 32);
    for (size_t i = 0; i < N; ++i) scalars[i * 32 + 31] = uint8_t(1 + i);
    auto encapsulate = [&] {
        return sm9::sm9_ibe_kem_encap_batch_cuda(ppube, ids.data(), ioff.data(), ilen.data(),
                                                32, c65.data(), k_enc.data(), N, scalars.data());
    };
    CHECK(sm9::ibe_kem_encap_batch(ws, ppube, ids.data(), ioff.data(), ilen.data(), 32,
                                  c_ref.data(), k_ref.data(), N, scalars.data()) == Status::Ok,
          "IBE fixed-scalar reference");
    CHECK(encapsulate() && c65 == c_ref && k_enc == k_ref, "IBE staged encapsulation differs");
    // Change the master key in place and switch back. Match the workspace
    // on both calls, including when the caller reuses the same address.
    {
        GpuWorkspace reference;
        std::vector<uint8_t> ct(N * 65), key(N * 32);
        for (const uint8_t* secret : {ksB, ke}) {
            CHECK(sm9::sm9_ibe_master_pubkey_cuda(secret, ppube), "IBE switching master key");
            CHECK(sm9::ibe_kem_encap_batch(reference, ppube, ids.data(), ioff.data(), ilen.data(), 32,
                                            ct.data(), key.data(), N, scalars.data()) == Status::Ok,
                  "IBE switched master reference");
            CHECK(encapsulate() && c65 == ct && k_enc == key, "IBE stale public pairing");
        }
    }
    // Compare standalone decapsulation with workspace keys before and
    // after the cooperative pairing cutoff, including a partial last block.
    {
        constexpr size_t cap = 2049;
        std::vector<size_t> off(cap), len(cap);
        std::vector<uint8_t> priv(cap * 129), ct(cap * 65), ref(cap * 32);
        for (size_t i = 0; i < cap; ++i) {
            const size_t j = i % N;
            off[i] = ioff[j];
            len[i] = ilen[j];
            std::memcpy(priv.data() + i * 129, deb.data() + j * 129, 129);
            std::memcpy(ct.data() + i * 65, c_ref.data() + j * 65, 65);
            std::memcpy(ref.data() + i * 32, k_ref.data() + j * 32, 32);
        }
        for (size_t batch : {size_t(31), cap - 2, cap - 1, cap}) {
            const std::vector<uint8_t> untouched(batch * 32, 0xa5);
            auto keys = untouched;
            auto decap = [&]() {
                return sm9::sm9_ibe_kem_decap_batch_cuda(priv.data(), ids.data(), off.data(), len.data(),
                                                         ct.data(), 32, keys.data(), batch);
            };
            CHECK(decap() && std::equal(keys.begin(), keys.end(), ref.begin()), "IBE decapsulation boundary");
            keys = untouched;
            ct[(batch - 1) * 65] = 0;
            CHECK(!decap() && keys == untouched, "IBE invalid final point exposed output");
            ct[(batch - 1) * 65] = 4;
            priv[29 * 129] = 0;
            CHECK(!decap() && keys == untouched, "IBE invalid private key exposed output");
            priv[29 * 129] = 4;
        }
    }
    const std::vector<uint8_t> no_ct(N * 65, 0x55), no_key(N * 32, 0x55);
    c65 = no_ct;
    k_enc = no_key;
    scalars.back() = 0;
    CHECK(!encapsulate() && c65 == no_ct && k_enc == no_key, "IBE invalid tail scalar");
    scalars.back() = uint8_t(N);
    ppube[0] = 0;
    CHECK(!encapsulate() && c65 == no_ct && k_enc == no_key, "IBE invalid master key");

    std::printf("[v13 Test] SM9 Workspace MPK cache & async verify: PASS (hits=%zu, misses=%zu)\n",
                st4.sm9_mpk_cache_hits, st4.sm9_mpk_cache_misses);
    return true;
}
#endif

#ifdef GUOMI_HAS_ACCELERATOR
static bool test_multistream_concurrency() {
    if (!BackendSelector::is_available(BackendSelector::primary_gpu_backend())) return true;

    std::atomic<bool> ok{true};
    std::vector<std::thread> workers;

#ifdef GUOMI_ENABLE_SM3
    workers.emplace_back([&]() {
        GpuWorkspace ws;
        const size_t N = 512, L = 192;
        std::vector<uint8_t> m(N * L), d_ref(N * 32), d_gpu(N * 32);
        std::vector<size_t> off(N), len(N, L);
        for (size_t i = 0; i < m.size(); ++i) m[i] = (uint8_t)(i * 19u + 3u);
        for (size_t i = 0; i < N; ++i) off[i] = i * L;
        sm3::hash_messages_batch_cpu(m.data(), off.data(), len.data(), d_ref.data(), N);
        for (int it = 0; it < 20; ++it) {
            if (sm3::hash_messages_batch(ws, m.data(), off.data(), len.data(), d_gpu.data(), N) != Status::Ok ||
                std::memcmp(d_ref.data(), d_gpu.data(), N * 32) != 0) {
                ok.store(false);
                return;
            }
        }
    });
#endif

#ifdef GUOMI_ENABLE_SM4
    workers.emplace_back([&]() {
        GpuWorkspace ws;
        const uint8_t key[16] = {1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16};
        const uint8_t iv[16]  = {16,15,14,13,12,11,10,9,8,7,6,5,4,3,2,1};
        const size_t BYTES = 65536;
        std::vector<uint8_t> pt(BYTES), ct(BYTES), rt(BYTES);
        for (size_t i = 0; i < BYTES; ++i) pt[i] = (uint8_t)(i ^ 0x5Au);
        for (int it = 0; it < 20; ++it) {
            sm4::Sm4CtrState s1{}, s2{};
            sm4::sm4_ctr_init(s1, key, iv);
            sm4::sm4_ctr_init(s2, key, iv);
            if (sm4::ctr_crypt(ws, s1, pt.data(), ct.data(), BYTES) != Status::Ok ||
                sm4::ctr_crypt(ws, s2, ct.data(), rt.data(), BYTES) != Status::Ok ||
                std::memcmp(pt.data(), rt.data(), BYTES) != 0) {
                ok.store(false);
                return;
            }
        }
    });
#endif

#ifdef GUOMI_ENABLE_SM2
    workers.emplace_back([&]() {
        GpuWorkspace ws;
        const size_t N = 32;
        std::vector<uint8_t> priv(N * 32, 0u), pub(N * 64), sig(N * 64), valid(N);
        for (size_t i = 0; i < N; ++i) priv[i * 32 + 31] = (uint8_t)(i + 11u);
        if (sm2::pubkey_from_privkey(ws, priv.data(), pub.data(), N) != Status::Ok) { ok.store(false); return; }
        std::vector<uint8_t> ids(N * 16), msgs(N * 32);
        std::vector<size_t> io(N), il(N, 16), mo(N), ml(N, 32);
        for (size_t i = 0; i < N; ++i) {
            std::memcpy(ids.data() + i * 16, sm2::DEFAULT_ID, 16);
            io[i] = i * 16; mo[i] = i * 32;
            msgs[i * 32] = (uint8_t)i;
        }
        for (int it = 0; it < 8; ++it) {
            if (sm2::sign_messages_batch(ws, priv.data(), pub.data(), ids.data(), io.data(), il.data(),
                                         msgs.data(), mo.data(), ml.data(), sig.data(), N) != Status::Ok ||
                sm2::verify_messages_batch(ws, pub.data(), ids.data(), io.data(), il.data(),
                                           msgs.data(), mo.data(), ml.data(), sig.data(), valid.data(), N) != Status::Ok) {
                ok.store(false);
                return;
            }
            for (size_t i = 0; i < N; ++i) {
                if (valid[i] != 1u) { ok.store(false); return; }
            }
        }
    });
#endif

#ifdef GUOMI_ENABLE_SM9
    workers.emplace_back([&]() {
        GpuWorkspace ws;
        const uint8_t ks[32] = {
            0x00,0x01,0x30,0xE7,0x84,0x59,0xD7,0x85,0x45,0xCB,0x54,0xC5,0x87,0xE0,0x2C,0xF4,
            0x80,0xCE,0x0B,0x66,0x34,0x0F,0x31,0x9F,0x34,0x8A,0x1D,0x5B,0x1F,0x2D,0xC5,0xF4
        };
        uint8_t ppubs[129];
        if (!sm9::sm9_ibs_master_pubkey_cuda(ks, ppubs)) { ok.store(false); return; }
        const size_t N = 16;
        std::vector<uint8_t> ids(N * 8, 'A'), msgs(N * 24, 'M'), dsa(N * 65), h(N * 32), s(N * 65), v(N);
        std::vector<size_t> io(N), il(N, 8), mo(N), ml(N, 24);
        for (size_t i = 0; i < N; ++i) { io[i] = i * 8; mo[i] = i * 24; ids[i * 8] = (uint8_t)('a' + i); }
        if (!sm9::sm9_ibs_keygen_batch_cuda(ks, ids.data(), io.data(), il.data(), dsa.data(), N)) { ok.store(false); return; }
        for (int it = 0; it < 5; ++it) {
            if (sm9::ibs_sign_batch(ws, ppubs, dsa.data(), msgs.data(), mo.data(), ml.data(), h.data(), s.data(), N) != Status::Ok ||
                sm9::ibs_verify_batch(ws, ppubs, ids.data(), io.data(), il.data(),
                                      msgs.data(), mo.data(), ml.data(), h.data(), s.data(), v.data(), N) != Status::Ok) {
                ok.store(false);
                return;
            }
            for (size_t i = 0; i < N; ++i) {
                if (v[i] != 1u) { ok.store(false); return; }
            }
        }
    });
#endif

    for (auto& t : workers) t.join();
    CHECK(ok.load(), "multi-stream concurrent worker failed");
    std::printf("[v13 Test] %zu-thread multi-stream concurrency    : PASS\n", workers.size());
    return true;
}
#endif

#ifdef GUOMI_BUILD_C_API
static bool test_c_abi_sanity() {
    CHECK(opensmx_abi_version() == OPENSMX_C_ABI_VERSION, "C ABI version mismatch");
    CHECK(opensmx_has_component("core") == 1, "C ABI must report core");
    CHECK(opensmx_has_component("c_api") == 1, "C ABI must report c_api");
    CHECK(opensmx_has_component("nonexistent") == 0, "C ABI unknown component must return 0");

    opensmx_workspace_t* ws = nullptr;
    opensmx_dispatcher_t* disp = nullptr;
    CHECK(opensmx_workspace_create(&ws) == OPENSMX_OK && ws != nullptr, "C workspace create");
    CHECK(opensmx_dispatcher_create(&disp) == OPENSMX_OK && disp != nullptr, "C dispatcher create");

    if (opensmx_has_component("sm3")) {
        uint8_t d1[32] = {0}, d2[32] = {0};
        const uint8_t msg[] = {'a', 'b', 'c'};
        size_t off = 0, len = 3;
        CHECK(opensmx_sm3_cpu(msg, 3, d1) == OPENSMX_OK, "C sm3_cpu");
        opensmx_dispatch_decision_t dec{};
        CHECK(opensmx_dispatcher_sm3_hash_batch(disp, ws, msg, &off, &len, d2, 1, nullptr, &dec) == OPENSMX_OK,
              "C dispatcher sm3");
        CHECK(std::memcmp(d1, d2, 32) == 0, "C dispatcher sm3 mismatch");

        const uint8_t hk[16] = {1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16};
        uint8_t m1[32] = {0}, m2[32] = {0};
        CHECK(opensmx_sm3_hmac_cpu(hk, 16, msg, 3, m1) == OPENSMX_OK, "C sm3_hmac_cpu");
        CHECK(opensmx_dispatcher_sm3_hmac_batch(disp, ws, hk, 16, msg, &off, &len, m2, 1, nullptr, &dec) == OPENSMX_OK,
              "C dispatcher sm3_hmac");
        CHECK(std::memcmp(m1, m2, 32) == 0, "C dispatcher sm3_hmac mismatch");
    }

    if (opensmx_has_component("sm4")) {
        const uint8_t k[16] = {0x01,0x23,0x45,0x67,0x89,0xab,0xcd,0xef,0xfe,0xdc,0xba,0x98,0x76,0x54,0x32,0x10};
        const uint8_t iv[12] = {0,0,0x12,0x34,0x56,0x78,0,0,0,0,0xab,0xcd};
        const uint8_t pt[32] = "OpenSMX v13.2 SM4-GCM C99 check";
        uint8_t ct[32] = {0}, rt[32] = {0}, tag[16] = {0};
        opensmx_dispatch_decision_t dec{};
        CHECK(opensmx_dispatcher_sm4_gcm_encrypt(disp, ws, k, iv, 12, nullptr, 0, pt, ct, 32, tag, 16, nullptr, &dec) == OPENSMX_OK,
              "C dispatcher sm4_gcm_encrypt");
        CHECK(opensmx_dispatcher_sm4_gcm_decrypt(disp, ws, k, iv, 12, nullptr, 0, ct, rt, 32, tag, 16, nullptr, &dec) == OPENSMX_OK,
              "C dispatcher sm4_gcm_decrypt");
        CHECK(std::memcmp(pt, rt, 32) == 0, "C dispatcher sm4_gcm roundtrip mismatch");
        tag[0] ^= 1u;
        CHECK(opensmx_dispatcher_sm4_gcm_decrypt(disp, ws, k, iv, 12, nullptr, 0, ct, rt, 32, tag, 16, nullptr, &dec) == OPENSMX_ERR_VERIFY_FAILED,
              "C dispatcher sm4_gcm tamper reject");
    }

    opensmx_workspace_stats_t stats{};
    CHECK(opensmx_workspace_get_stats(ws, &stats) == OPENSMX_OK, "C workspace get_stats");
    opensmx_dispatcher_destroy(disp);
    opensmx_workspace_destroy(ws);
    std::printf("[v13 Test] C99 ABI sanity check                  : PASS\n");
    return true;
}
#endif

int main() {
    bool all_ok = true;
    all_ok &= test_version_and_status();
#ifdef GUOMI_ENABLE_CANN
    all_ok &= test_cann_secret_scrub();
#endif
#if (defined(GUOMI_ENABLE_CANN) || defined(GUOMI_ENABLE_MACA)) && (defined(GUOMI_ENABLE_SM3) || defined(GUOMI_ENABLE_SM9))
    all_ok &= test_vendor_workspace_sizes();
#endif
    all_ok &= test_dispatcher_csv_json_budget();
#ifdef GUOMI_ENABLE_SM3
    all_ok &= test_sm3_workspace_and_dispatch();
#endif
#ifdef GUOMI_ENABLE_SM4
    all_ok &= test_sm4_workspace_and_dispatch();
#ifdef GUOMI_HAS_ACCELERATOR
    all_ok &= test_sm4_chunk_boundaries();
    all_ok &= test_sm4_dense_packets();
    all_ok &= test_gcm_uneven_partitions();
#endif
#endif
#ifdef GUOMI_ENABLE_SM2
    all_ok &= test_sm2_der_integer_boundaries();
#endif
#if defined(GUOMI_ENABLE_SM2) && defined(GUOMI_HAS_ACCELERATOR)
    all_ok &= test_sm2_sign_batch_boundary();
    all_ok &= test_sm2_verify_batch_boundaries();
    all_ok &= test_sm2_der_bitmap_and_async();
#endif
#if defined(GUOMI_ENABLE_SM9) && defined(GUOMI_HAS_ACCELERATOR)
    all_ok &= test_sm9_standalone_agreement();
    all_ok &= test_sm9_standalone_mpk_rotation();
    all_ok &= test_sm9_workspace_mpk_cache();
#endif
#ifdef GUOMI_HAS_ACCELERATOR
    all_ok &= test_multistream_concurrency();
#endif
#ifdef GUOMI_BUILD_C_API
    all_ok &= test_c_abi_sanity();
#endif

    if (all_ok) {
        std::printf("\nALL ENGINEERING TESTS PASSED!\n");
        return 0;
    }
    std::fprintf(stderr, "\nONE OR MORE ENGINEERING TESTS FAILED!\n");
    return 1;
}
