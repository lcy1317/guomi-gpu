// Compare standalone verification of raw, uncompressed SM9-IBS signatures.
// Fixed test fixtures only. The library generates fresh signing randomness.
#include <guomi_gpu/sm9.h>
extern "C" {
#include <gmssl/sm9.h>
#include <gmssl/mem.h>
#include <gmssl/version.h>
}
#include <omp.h>
#include <algorithm>
#include <array>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <set>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
using Bytes = std::vector<uint8_t>;
using Clock = std::chrono::steady_clock;
using namespace guomi::sm9;
void check(bool ok, const char* reason) { if (!ok) throw std::runtime_error(reason); }

struct Case {
    size_t n;
    std::array<uint8_t,129> mpk{};
    Bytes ids, msgs, h, s;
    std::vector<size_t> io, il, mo, ml;
    explicit Case(size_t count, unsigned master_index)
        : n(count), ids(16*n), msgs(64*n), h(32*n), s(65*n),
          io(n), il(n,12), mo(n), ml(n,64) {
        // OpenSMX bench_e2e SM9 fixtures, with a second test master for the optional rotation control.
        std::array<uint8_t,32> ks{{
            0x00,0x01,0x30,0xE7,0x84,0x59,0xD7,0x85,0x45,0xCB,0x54,0xC5,0x87,0xE0,0x2C,0xF4,
            0x80,0xCE,0x0B,0x66,0x34,0x0F,0x31,0x9F,0x34,0x8A,0x1D,0x5B,0x1F,0x2D,0xC5,0xF4}};
        ks.back() ^= uint8_t(master_index);
        uint64_t seed = 0x534D394D53470004ULL;
        std::set<std::string> identities, messages;
        for (size_t i = 0; i < n; ++i) {
            io[i] = i*16; mo[i] = i*64;
            auto* id = reinterpret_cast<char*>(ids.data()+io[i]);
            check(std::snprintf(id,16,"alice_%06u",unsigned(n==1?1:i))==12,"identity size");
            for (size_t j = 0; j < 64; j += 8) {
                uint64_t z = (seed += 0x9E3779B97F4A7C15ULL);
                z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
                z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
                z ^= z >> 31;
                if (n==1) z=0x3333333333333333ULL;
                std::memcpy(msgs.data()+mo[i]+j,&z,8);
            }
            identities.emplace(id,12);
            messages.emplace(reinterpret_cast<const char*>(msgs.data()+mo[i]),64);
        }
        check(identities.size()==n && messages.size()==n,"non-unique input");
        Bytes ds(65*n);
        const bool ok = sm9_ibs_master_pubkey_cuda(ks.data(),mpk.data()) &&
            sm9_ibs_keygen_batch_cuda(ks.data(),ids.data(),io.data(),il.data(),ds.data(),n) &&
            sm9_ibs_sign_batch_cuda(mpk.data(),ds.data(),msgs.data(),mo.data(),ml.data(),h.data(),s.data(),n);
        gmssl_secure_clear(ds.data(),ds.size());
        gmssl_secure_clear(ks.data(),ks.size());
        check(ok,"OpenSMX test-vector setup");
    }
};

bool opensmx(const Case& c, Bytes& valid) {
    // This standalone API synchronizes and copies the validity bitmap to host.
    return sm9_ibs_verify_batch_cuda(c.mpk.data(),c.ids.data(),c.io.data(),c.il.data(),
        c.msgs.data(),c.mo.data(),c.ml.data(),c.h.data(),c.s.data(),valid.data(),c.n);
}

int gm_item(const Case& c, size_t i, const SM9_SIGN_MASTER_KEY& master) {
    SM9_SIGNATURE sig{};
    SM9_SIGN_CTX ctx{};
    sm9_z256_from_bytes(sig.h,c.h.data()+i*32);
    if (sm9_z256_point_from_uncompressed_octets(&sig.S,c.s.data()+i*65)!=1 ||
        sm9_verify_init(&ctx)!=1 || sm9_verify_update(&ctx,c.msgs.data()+c.mo[i],c.ml[i])!=1)
        return -1;
    return sm9_do_verify(&master,reinterpret_cast<const char*>(c.ids.data()+c.io[i]),
                         c.il[i],&ctx.sm3_ctx,&sig);
}

bool gmssl_batch(const Case& c, Bytes& valid, int workers, int& observed) {
    // Match raw wire inputs, decode one MPK per batch and one signature per call.
    SM9_SIGN_MASTER_KEY master{};
    if (sm9_z256_twist_point_from_uncompressed_octets(&master.Ppubs,c.mpk.data())!=1) return false;
    int error = 0;
    if (workers == 1) {
        observed = 1;
        for (size_t i = 0; i < c.n; ++i) {
            const int ret = gm_item(c,i,master);
            valid[i] = uint8_t(ret);
            error |= ret != 0 && ret != 1;
        }
    } else {
        #pragma omp parallel for num_threads(workers) schedule(dynamic,1) reduction(|:error)
        for (size_t i = 0; i < c.n; ++i) {
            if (i == 0) observed = omp_get_num_threads();
            const int ret = gm_item(c,i,master);
            valid[i] = uint8_t(ret);
            error |= ret != 0 && ret != 1;
        }
    }
    return !error;
}

void measure(std::vector<Case>& cases, int workers, int warm, int runs) {
    const auto n = cases.front().n;
    Bytes valid(n);
    std::vector<double> samples;
    int observed = 0;
    auto trial = [&](Case& c, bool tamper) {
        std::fill(valid.begin(),valid.end(),0xff);
        if (tamper) c.msgs.back() ^= 1u;
        const auto begin=Clock::now();
        const bool ok=workers ? gmssl_batch(c,valid,workers,observed) : opensmx(c,valid);
        const auto end=Clock::now();
        if (tamper) c.msgs.back() ^= 1u;
        check(ok,"verification API failure");
        if (workers) check(observed==workers,"OpenMP used fewer threads than requested");
        for (size_t i=0; i<n; ++i)
            check(valid[i] == uint8_t(!tamper || i+1<n),"wrong validity bitmap");
        return std::chrono::duration<double,std::milli>(end-begin).count();
    };
    // Alternating keys replace the one-entry public pairing cache on every invocation.
    for (int i=0; i<warm+runs; ++i) {
        const double ms=trial(cases[size_t(i)%cases.size()],false);
        if (i>=warm) samples.push_back(ms);
    }
    for (auto& c : cases) trial(c,true);
    auto ordered=samples;
    std::sort(ordered.begin(),ordered.end());
    const double median=(ordered[(runs-1)/2]+ordered[runs/2])/2.0;
    double mean=0;
    for (double x : samples) mean+=x;
    mean /= runs;
    std::printf("{\"operation\":\"SM9-IBS Verify\",\"implementation\":\"%s\","
                "\"opensmx_sha\":\"33930e8da5ea956460b69a081cfc0a7d621d6123\","
                "\"gmssl_sha\":\"24ae482701a7b124826c382fffc55c19f76d475d\","
                "\"gmssl_version\":\"%s\",\"omp_threads\":%d,\"batch_size\":%zu,"
                "\"id_bytes\":12,\"message_bytes\":64,\"unique_ids\":%zu,\"unique_msgs\":%zu,"
                "\"mpk_pattern\":\"%s\",\"includes_h2d_d2h\":%s,\"host_assist\":false,"
                "\"warmup\":%d,\"runs\":%d,\"mean_ms\":%.7f,\"median_ms\":%.7f,"
                "\"ops_per_s_from_median\":%.3f,\"ops_per_s_from_mean\":%.3f,"
                "\"checked_items_per_run\":%zu,\"tamper_checked\":true,\"verified\":true,\"raw_ms\":[",
                !workers?"OpenSMX CUDA standalone":workers==1?"GmSSL serial":"GmSSL OpenMP",
                GMSSL_VERSION_STR,observed,n,n,n,cases.size()==1?"fixed":"alternating",
                workers?"false":"true",warm,runs,mean,median,n*1000.0/median,n*1000.0/mean,n);
    for (int i=0;i<runs;++i) std::printf("%s%.7f",i?",":"",samples[i]);
    std::puts("]}");
    std::fflush(stdout);
}

int argument(const char* s, int low, int high) {
    char* end=nullptr;
    long x=std::strtol(s,&end,10);
    check(s!=end && *end=='\0' && x>=low && x<=high,"argument outside range");
    return int(x);
}
} // namespace

int main(int argc,char** argv) try {
    check(argc<=6,"usage: sm9_compare [N=1024] [runs=5] [warmup=2] [threads=max] [fixed|alternating]");
    int n=argc>1?argument(argv[1],1,8192):1024;
    int runs=argc>2?argument(argv[2],3,1000):5;
    int warm=argc>3?argument(argv[3],1,100):2;
    int threads=argc>4?argument(argv[4],1,1024):omp_get_max_threads();
    std::string pattern=argc>5?argv[5]:"fixed";
    check(pattern=="fixed" || pattern=="alternating","expected fixed or alternating");
    omp_set_dynamic(0);
    std::vector<Case> cases;
    cases.emplace_back(n,0);
    if (pattern=="alternating") {
        cases.emplace_back(n,1);
        check(cases[0].mpk!=cases[1].mpk,"identical master keys");
    }
    measure(cases,0,warm,runs);
    measure(cases,1,warm,runs);
    if (std::min(n,threads)>1) measure(cases,std::min(n,threads),warm,runs);
    return 0;
} catch (const std::exception& e) {
    std::fprintf(stderr,"sm9_compare: %s\n",e.what());
    return 1;
}
