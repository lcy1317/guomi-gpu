#include "backends/cann/cann_runtime.h"
#include <mutex>
#include <string>

namespace guomi {
namespace cann {

namespace {

struct CannState {
    std::once_flag init_once;
    bool ok = false;
    int device_id = 0;
    int aiv_cores = 48;
    int aic_cores = 24;
    int l2_bytes = 192 * 1024 * 1024;
    size_t hbm_total = 0;
    std::string soc_name = "Ascend NPU";
};

CannState& state() {
    static CannState st;
    return st;
}

void detect_soc_specs(const std::string& soc, int& aiv, int& aic, int& l2_bytes) {
    // Official Ascend 910B series specs from CANN platform_config/*.ini
    if (soc.find("910B1") != std::string::npos || soc.find("910B2") != std::string::npos) {
        aic = 24; aiv = 48; l2_bytes = 192 * 1024 * 1024;
    } else if (soc.find("910B3") != std::string::npos || soc.find("910B4") != std::string::npos) {
        if (soc.find("910B4-1") != std::string::npos) {
            aic = 10; aiv = 20; l2_bytes = 192 * 1024 * 1024;
        } else {
            aic = 20; aiv = 40; l2_bytes = 192 * 1024 * 1024;
        }
    } else if (soc.find("910_93") != std::string::npos) {
        aic = 24; aiv = 48; l2_bytes = 192 * 1024 * 1024;
    } else if (soc.find("310P") != std::string::npos) {
        aic = 8; aiv = 8; l2_bytes = 16 * 1024 * 1024;
    } else {
        aic = 24; aiv = 48; l2_bytes = 192 * 1024 * 1024;
    }
}

} // namespace

bool ensure_init() noexcept {
#ifdef GUOMI_ENABLE_CANN
    auto& st = state();
    std::call_once(st.init_once, [&st]() {
        aclError err = aclInit(nullptr);
        if (err != ACL_SUCCESS && err != ACL_ERROR_REPEAT_INITIALIZE) {
            st.ok = false;
            return;
        }
        uint32_t cnt = 0;
        if (aclrtGetDeviceCount(&cnt) != ACL_SUCCESS || cnt == 0) {
            st.ok = false;
            return;
        }
        int dev = 0;
        if (const char* env_dev = std::getenv("ASCEND_RT_VISIBLE_DEVICES")) {
            (void)env_dev; // logical device 0 in visible mask
        }
        if (aclrtSetDevice(dev) != ACL_SUCCESS) {
            st.ok = false;
            return;
        }
        st.device_id = dev;
        const char* soc = aclrtGetSocName();
        if (soc && soc[0]) {
            st.soc_name = soc;
        }
        detect_soc_specs(st.soc_name, st.aiv_cores, st.aic_cores, st.l2_bytes);
        size_t free_b = 0, total_b = 0;
        if (aclrtGetMemInfo(ACL_HBM_MEM, &free_b, &total_b) == ACL_SUCCESS && total_b > 0) {
            st.hbm_total = total_b;
        } else if (aclrtGetMemInfo(ACL_DDR_MEM, &free_b, &total_b) == ACL_SUCCESS && total_b > 0) {
            st.hbm_total = total_b;
        }
        st.ok = true;
    });
    if (st.ok) {
        // Ensure calling host thread has device context bound
        int cur = -1;
        if (aclrtGetDevice(&cur) != ACL_SUCCESS || cur != st.device_id) {
            (void)aclrtSetDevice(st.device_id);
        }
    }
    return st.ok;
#else
    return false;
#endif
}

bool backend_available() noexcept {
    return ensure_init();
}

int aiv_core_count() noexcept {
    ensure_init();
    return state().aiv_cores;
}

int aic_core_count() noexcept {
    ensure_init();
    return state().aic_cores;
}

DeviceInfo query_device() noexcept {
    DeviceInfo info{};
    info.backend = BackendType::Cann;
    if (!ensure_init()) {
        info.name = "Ascend CANN Backend [Unavailable]";
        info.available = false;
        return info;
    }
    const auto& st = state();
    info.available = true;
    info.name = st.soc_name;
    info.compute_major = 22;  // dav-c220 / dav-2201
    info.compute_minor = 1;
    info.sm_count = st.aiv_cores;
    info.max_threads_per_sm = 64; // 64 x uint32 lanes per 256B AIV repeat
    info.l2_cache_bytes = st.l2_bytes;
    info.persisting_l2_max_bytes = 0;
    info.global_mem_bytes = st.hbm_total;
    return info;
}

} // namespace cann

bool cann_backend_available() {
    return cann::backend_available();
}

} // namespace guomi
