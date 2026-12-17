#include "guomi_gpu/dispatcher.h"
#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <map>
#include <sstream>
#include <thread>
#include <vector>

namespace guomi {

namespace {

std::string json_escape(const std::string& s) {
    std::string out;
    out.reserve(s.size() + 8);
    for (unsigned char c : s) {
        if (c == '\\') out += "\\\\";
        else if (c == '"') out += "\\\"";
        else if (c == '\n') out += "\\n";
        else if (c == '\r') out += "\\r";
        else if (c == '\t') out += "\\t";
        else if (c < 0x20u) {
            char buf[8];
            std::snprintf(buf, sizeof(buf), "\\u%04x", (unsigned)c);
            out += buf;
        } else {
            out += static_cast<char>(c);
        }
    }
    return out;
}

void compute_med_p95(std::vector<double> vals, double& med, double& p95) {
    if (vals.empty()) {
        med = 0.0;
        p95 = 0.0;
        return;
    }
    std::sort(vals.begin(), vals.end());
    size_t n = vals.size();
    med = (n % 2 == 1) ? vals[n / 2] : 0.5 * (vals[n / 2 - 1] + vals[n / 2]);
    size_t idx = (size_t)std::ceil(0.95 * (double)n);
    if (idx == 0) idx = 1;
    if (idx > n) idx = n;
    p95 = vals[idx - 1];
}

// Minimal strict-enough JSON reader for CalibrationProfile schema v1.
struct JsonReader {
    const std::string& s;
    size_t pos = 0;

    void skip_ws() {
        while (pos < s.size() && std::isspace((unsigned char)s[pos])) ++pos;
    }

    bool consume(char c) {
        skip_ws();
        if (pos < s.size() && s[pos] == c) {
            ++pos;
            return true;
        }
        return false;
    }

    bool peek(char c) {
        skip_ws();
        return pos < s.size() && s[pos] == c;
    }

    bool parse_string(std::string& out) {
        skip_ws();
        if (pos >= s.size() || s[pos] != '"') return false;
        ++pos;
        out.clear();
        while (pos < s.size()) {
            char c = s[pos++];
            if (c == '"') return true;
            if (c == '\\') {
                if (pos >= s.size()) return false;
                char esc = s[pos++];
                switch (esc) {
                    case '"':  out += '"'; break;
                    case '\\': out += '\\'; break;
                    case '/':  out += '/'; break;
                    case 'n':  out += '\n'; break;
                    case 'r':  out += '\r'; break;
                    case 't':  out += '\t'; break;
                    case 'b':  out += '\b'; break;
                    case 'f':  out += '\f'; break;
                    case 'u':
                        if (pos + 4 > s.size()) return false;
                        pos += 4;
                        out += '?';
                        break;
                    default: return false;
                }
            } else {
                out += c;
            }
        }
        return false;
    }

    bool parse_number(double& out) {
        skip_ws();
        if (pos >= s.size()) return false;
        const char* start = s.c_str() + pos;
        char* end = nullptr;
        out = std::strtod(start, &end);
        if (!end || end == start) return false;
        pos = (size_t)(end - s.c_str());
        return true;
    }

    bool skip_value() {
        skip_ws();
        if (pos >= s.size()) return false;
        char c = s[pos];
        if (c == '"') {
            std::string tmp;
            return parse_string(tmp);
        }
        if (c == '{') {
            ++pos;
            if (consume('}')) return true;
            while (true) {
                std::string k;
                if (!parse_string(k) || !consume(':') || !skip_value()) return false;
                if (consume('}')) return true;
                if (!consume(',')) return false;
            }
        }
        if (c == '[') {
            ++pos;
            if (consume(']')) return true;
            while (true) {
                if (!skip_value()) return false;
                if (consume(']')) return true;
                if (!consume(',')) return false;
            }
        }
        if (s.compare(pos, 4, "true") == 0)  { pos += 4; return true; }
        if (s.compare(pos, 5, "false") == 0) { pos += 5; return true; }
        if (s.compare(pos, 4, "null") == 0)  { pos += 4; return true; }
        double num = 0.0;
        return parse_number(num);
    }
};

std::vector<std::string> split_csv_line(const std::string& line) {
    std::vector<std::string> fields;
    std::string cur;
    bool in_quotes = false;
    for (size_t i = 0; i < line.size(); ++i) {
        char c = line[i];
        if (c == '"') {
            if (in_quotes && i + 1 < line.size() && line[i + 1] == '"') {
                cur += '"';
                ++i;
            } else {
                in_quotes = !in_quotes;
            }
        } else if (c == ',' && !in_quotes) {
            fields.push_back(cur);
            cur.clear();
        } else if (c != '\r' && c != '\n') {
            cur += c;
        }
    }
    fields.push_back(cur);
    return fields;
}

size_t default_crossover_threshold(OpKind op) noexcept {
    switch (op) {
        case OpKind::Sm3Hash:      return 512u;
        case OpKind::Sm4Ctr:       return 4096u; // 64 KiB (16B blocks)
        case OpKind::Sm4Ecb:       return 4096u; // 64 KiB (16B blocks)
        case OpKind::Sm2Sign:      return 64u;
        case OpKind::Sm2Verify:    return 64u;
        case OpKind::Sm9IbsSign:   return 32u;
        case OpKind::Sm9IbsVerify: return 32u;
        case OpKind::Sm9IbeEncap:  return 32u;
        case OpKind::Sm9IbeDecap:  return 32u;
    }
    return 512u;
}

void interpolate_curve(const std::vector<CalibrationPoint>& pts, size_t batch,
                       double& cpu_p50, double& gpu_p50, double& gpu_p95) {
    if (pts.empty()) {
        cpu_p50 = gpu_p50 = gpu_p95 = 0.0;
        return;
    }
    if (pts.size() == 1 || batch <= pts.front().batch) {
        double ratio = (pts.front().batch > 0 && batch < pts.front().batch)
                     ? (double)batch / (double)pts.front().batch
                     : 1.0;
        cpu_p50 = pts.front().cpu_p50_us * ratio;
        gpu_p50 = pts.front().gpu_p50_us; // GPU launch latency floor
        gpu_p95 = pts.front().gpu_p95_us;
        return;
    }
    if (batch >= pts.back().batch) {
        const auto& a = pts[pts.size() - 2];
        const auto& b = pts.back();
        double db = (double)(b.batch - a.batch);
        double extra = (double)(batch - b.batch);
        if (db > 0.0) {
            double slope_cpu = std::max(0.0, (b.cpu_p50_us - a.cpu_p50_us) / db);
            double slope_g50 = std::max(0.0, (b.gpu_p50_us - a.gpu_p50_us) / db);
            double slope_g95 = std::max(0.0, (b.gpu_p95_us - a.gpu_p95_us) / db);
            cpu_p50 = b.cpu_p50_us + slope_cpu * extra;
            gpu_p50 = b.gpu_p50_us + slope_g50 * extra;
            gpu_p95 = b.gpu_p95_us + slope_g95 * extra;
        } else {
            double scale = (b.batch > 0) ? (double)batch / (double)b.batch : 1.0;
            cpu_p50 = b.cpu_p50_us * scale;
            gpu_p50 = b.gpu_p50_us * scale;
            gpu_p95 = b.gpu_p95_us * scale;
        }
        return;
    }
    for (size_t i = 0; i + 1 < pts.size(); ++i) {
        const auto& a = pts[i];
        const auto& b = pts[i + 1];
        if (batch >= a.batch && batch <= b.batch) {
            if (batch == a.batch || b.batch == a.batch) {
                cpu_p50 = a.cpu_p50_us;
                gpu_p50 = a.gpu_p50_us;
                gpu_p95 = a.gpu_p95_us;
                return;
            }
            if (batch == b.batch) {
                cpu_p50 = b.cpu_p50_us;
                gpu_p50 = b.gpu_p50_us;
                gpu_p95 = b.gpu_p95_us;
                return;
            }
            double t = (double)(batch - a.batch) / (double)(b.batch - a.batch);
            cpu_p50 = a.cpu_p50_us + t * (b.cpu_p50_us - a.cpu_p50_us);
            gpu_p50 = a.gpu_p50_us + t * (b.gpu_p50_us - a.gpu_p50_us);
            gpu_p95 = a.gpu_p95_us + t * (b.gpu_p95_us - a.gpu_p95_us);
            return;
        }
    }
    cpu_p50 = pts.back().cpu_p50_us;
    gpu_p50 = pts.back().gpu_p50_us;
    gpu_p95 = pts.back().gpu_p95_us;
}

} // namespace

const char* op_kind_name(OpKind op) noexcept {
    switch (op) {
        case OpKind::Sm3Hash:      return "sm3_hash";
        case OpKind::Sm4Ctr:       return "sm4_ctr";
        case OpKind::Sm4Ecb:       return "sm4_ecb";
        case OpKind::Sm2Sign:      return "sm2_sign";
        case OpKind::Sm2Verify:    return "sm2_verify";
        case OpKind::Sm9IbsSign:   return "sm9_ibs_sign";
        case OpKind::Sm9IbsVerify: return "sm9_ibs_verify";
        case OpKind::Sm9IbeEncap:  return "sm9_ibe_encap";
        case OpKind::Sm9IbeDecap:  return "sm9_ibe_decap";
    }
    return "unknown";
}

bool parse_op_kind(const std::string& name, OpKind& out) noexcept {
    std::string low;
    low.reserve(name.size());
    for (unsigned char c : name) low += (char)std::tolower(c);
    if (low == "sm3" || low == "sm3_hash")              { out = OpKind::Sm3Hash;      return true; }
    if (low == "sm4_ctr" || low == "sm4-ctr")           { out = OpKind::Sm4Ctr;       return true; }
    if (low == "sm4_ecb" || low == "sm4-ecb")           { out = OpKind::Sm4Ecb;       return true; }
    if (low == "sm2_sign" || low == "sm2-sign")         { out = OpKind::Sm2Sign;      return true; }
    if (low == "sm2_verify" || low == "sm2-verify")     { out = OpKind::Sm2Verify;    return true; }
    if (low == "sm9_ibs_sign" || low == "sm9-ibs-sign") { out = OpKind::Sm9IbsSign;   return true; }
    if (low == "sm9_ibs_verify" || low == "sm9-ibs-verify") { out = OpKind::Sm9IbsVerify; return true; }
    if (low == "sm9_ibe_encap" || low == "sm9-ibe-encap")   { out = OpKind::Sm9IbeEncap;  return true; }
    if (low == "sm9_ibe_decap" || low == "sm9-ibe-decap")   { out = OpKind::Sm9IbeDecap;  return true; }
    return false;
}

const OpCalibration* CalibrationProfile::find(OpKind op) const noexcept {
    for (const auto& c : ops) {
        if (c.op == op) return &c;
    }
    return nullptr;
}

void CalibrationProfile::upsert(const OpCalibration& cal) {
    OpCalibration sorted = cal;
    std::sort(sorted.points.begin(), sorted.points.end(),
              [](const CalibrationPoint& a, const CalibrationPoint& b) { return a.batch < b.batch; });
    if (sorted.crossover_batch == 0) {
        for (const auto& p : sorted.points) {
            if (p.gpu_p50_us > 0.0 && p.cpu_p50_us > 0.0 && p.gpu_p50_us <= p.cpu_p50_us) {
                sorted.crossover_batch = p.batch;
                break;
            }
        }
    }
    for (auto& existing : ops) {
        if (existing.op == sorted.op) {
            existing = std::move(sorted);
            return;
        }
    }
    ops.push_back(std::move(sorted));
}

Status CalibrationProfile::save_json(const std::string& path) const {
    if (path.empty()) return Status::InvalidArg;
    std::ofstream ofs(path, std::ios::out | std::ios::trunc);
    if (!ofs) return Status::IoError;

    ofs << "{\n";
    ofs << "  \"schema_version\": " << schema_version << ",\n";
    ofs << "  \"gpu_name\": \"" << json_escape(gpu_name) << "\",\n";
    ofs << "  \"compute_cap\": \"" << json_escape(compute_cap) << "\",\n";
    ofs << "  \"host_label\": \"" << json_escape(host_label) << "\",\n";
    ofs << "  \"sm_count\": " << sm_count << ",\n";
    ofs << "  \"cpu_threads\": " << cpu_threads << ",\n";
    ofs << "  \"ops\": [\n";
    for (size_t i = 0; i < ops.size(); ++i) {
        const auto& c = ops[i];
        ofs << "    {\n";
        ofs << "      \"op\": \"" << op_kind_name(c.op) << "\",\n";
        ofs << "      \"crossover_batch\": " << c.crossover_batch << ",\n";
        ofs << "      \"msg_bytes_ref\": " << c.msg_bytes_ref << ",\n";
        ofs << "      \"points\": [\n";
        for (size_t j = 0; j < c.points.size(); ++j) {
            const auto& p = c.points[j];
            char line[256];
            std::snprintf(line, sizeof(line),
                          "        {\"batch\": %zu, \"cpu_p50_us\": %.3f, \"gpu_p50_us\": %.3f, \"gpu_p95_us\": %.3f}%s\n",
                          p.batch, p.cpu_p50_us, p.gpu_p50_us, p.gpu_p95_us,
                          (j + 1 < c.points.size()) ? "," : "");
            ofs << line;
        }
        ofs << "      ]\n";
        ofs << "    }" << ((i + 1 < ops.size()) ? "," : "") << "\n";
    }
    ofs << "  ]\n";
    ofs << "}\n";
    ofs.flush();
    return ofs.good() ? Status::Ok : Status::IoError;
}

Status CalibrationProfile::load_json(const std::string& path) {
    if (path.empty()) return Status::InvalidArg;
    std::ifstream ifs(path);
    if (!ifs) return Status::IoError;
    std::ostringstream oss;
    oss << ifs.rdbuf();
    if (!ifs.good() && !ifs.eof()) return Status::IoError;

    std::string text = oss.str();
    JsonReader r{text, 0};
    if (!r.consume('{')) return Status::IoError;

    CalibrationProfile parsed{};
    bool has_schema = false;

    if (!r.peek('}')) {
        while (true) {
            std::string key;
            if (!r.parse_string(key) || !r.consume(':')) return Status::IoError;
            if (key == "schema_version") {
                double v = 0.0;
                if (!r.parse_number(v)) return Status::IoError;
                parsed.schema_version = (int)v;
                has_schema = true;
            } else if (key == "gpu_name") {
                if (!r.parse_string(parsed.gpu_name)) return Status::IoError;
            } else if (key == "compute_cap") {
                if (!r.parse_string(parsed.compute_cap)) return Status::IoError;
            } else if (key == "host_label") {
                if (!r.parse_string(parsed.host_label)) return Status::IoError;
            } else if (key == "sm_count") {
                double v = 0.0;
                if (!r.parse_number(v)) return Status::IoError;
                parsed.sm_count = (int)v;
            } else if (key == "cpu_threads") {
                double v = 0.0;
                if (!r.parse_number(v)) return Status::IoError;
                parsed.cpu_threads = (int)v;
            } else if (key == "ops") {
                if (!r.consume('[')) return Status::IoError;
                if (!r.peek(']')) {
                    while (true) {
                        if (!r.consume('{')) return Status::IoError;
                        OpCalibration cal{};
                        bool have_op = false;
                        if (!r.peek('}')) {
                            while (true) {
                                std::string ok;
                                if (!r.parse_string(ok) || !r.consume(':')) return Status::IoError;
                                if (ok == "op") {
                                    std::string op_name;
                                    if (!r.parse_string(op_name) || !parse_op_kind(op_name, cal.op)) {
                                        return Status::IoError;
                                    }
                                    have_op = true;
                                } else if (ok == "crossover_batch") {
                                    double v = 0.0;
                                    if (!r.parse_number(v) || v < 0.0) return Status::IoError;
                                    cal.crossover_batch = (size_t)v;
                                } else if (ok == "msg_bytes_ref") {
                                    double v = 0.0;
                                    if (!r.parse_number(v) || v < 0.0) return Status::IoError;
                                    cal.msg_bytes_ref = (size_t)v;
                                } else if (ok == "points") {
                                    if (!r.consume('[')) return Status::IoError;
                                    if (!r.peek(']')) {
                                        while (true) {
                                            if (!r.consume('{')) return Status::IoError;
                                            CalibrationPoint pt{};
                                            if (!r.peek('}')) {
                                                while (true) {
                                                    std::string pk;
                                                    if (!r.parse_string(pk) || !r.consume(':')) return Status::IoError;
                                                    double v = 0.0;
                                                    if (pk == "batch") {
                                                        if (!r.parse_number(v) || v < 0.0) return Status::IoError;
                                                        pt.batch = (size_t)v;
                                                    } else if (pk == "cpu_p50_us") {
                                                        if (!r.parse_number(v)) return Status::IoError;
                                                        pt.cpu_p50_us = v;
                                                    } else if (pk == "gpu_p50_us") {
                                                        if (!r.parse_number(v)) return Status::IoError;
                                                        pt.gpu_p50_us = v;
                                                    } else if (pk == "gpu_p95_us") {
                                                        if (!r.parse_number(v)) return Status::IoError;
                                                        pt.gpu_p95_us = v;
                                                    } else {
                                                        if (!r.skip_value()) return Status::IoError;
                                                    }
                                                    if (r.consume('}')) break;
                                                    if (!r.consume(',')) return Status::IoError;
                                                }
                                            } else {
                                                r.consume('}');
                                            }
                                            cal.points.push_back(pt);
                                            if (r.consume(']')) break;
                                            if (!r.consume(',')) return Status::IoError;
                                        }
                                    } else {
                                        r.consume(']');
                                    }
                                } else {
                                    if (!r.skip_value()) return Status::IoError;
                                }
                                if (r.consume('}')) break;
                                if (!r.consume(',')) return Status::IoError;
                            }
                        } else {
                            r.consume('}');
                        }
                        if (!have_op) return Status::IoError;
                        parsed.upsert(cal);
                        if (r.consume(']')) break;
                        if (!r.consume(',')) return Status::IoError;
                    }
                } else {
                    r.consume(']');
                }
            } else {
                if (!r.skip_value()) return Status::IoError;
            }
            if (r.consume('}')) break;
            if (!r.consume(',')) return Status::IoError;
        }
    } else {
        r.consume('}');
    }

    if (!has_schema || parsed.schema_version != 1) return Status::IoError;
    *this = std::move(parsed);
    return Status::Ok;
}

Status CalibrationProfile::import_paired_sm3_csv(const std::string& csv_path, size_t msg_bytes) {
    if (csv_path.empty()) return Status::InvalidArg;
    std::ifstream ifs(csv_path);
    if (!ifs) return Status::IoError;

    std::string header;
    if (!std::getline(ifs, header)) return Status::IoError;
    auto cols = split_csv_line(header);
    int idx_gpu = -1, idx_threads = -1, idx_batch = -1, idx_method = -1, idx_us = -1;
    for (int i = 0; i < (int)cols.size(); ++i) {
        if (cols[i] == "gpu") idx_gpu = i;
        else if (cols[i] == "threads") idx_threads = i;
        else if (cols[i] == "batch") idx_batch = i;
        else if (cols[i] == "method") idx_method = i;
        else if (cols[i] == "us") idx_us = i;
    }
    if (idx_batch < 0 || idx_method < 0 || idx_us < 0) return Status::IoError;

    struct Bucket {
        std::vector<double> gpu_us;
        std::vector<double> cpu_mt_us;
        std::vector<double> cpu_1t_us;
    };
    std::map<size_t, Bucket> buckets;
    std::string detected_gpu;
    int detected_threads = 1;

    std::string line;
    while (std::getline(ifs, line)) {
        if (line.empty()) continue;
        auto f = split_csv_line(line);
        int need = std::max({idx_gpu, idx_threads, idx_batch, idx_method, idx_us});
        if ((int)f.size() <= need) continue;

        if (idx_gpu >= 0 && detected_gpu.empty() && !f[idx_gpu].empty()) {
            detected_gpu = f[idx_gpu];
        }
        if (idx_threads >= 0 && !f[idx_threads].empty()) {
            int t = std::atoi(f[idx_threads].c_str());
            if (t > detected_threads) detected_threads = t;
        }
        char* end_b = nullptr;
        unsigned long long bval = std::strtoull(f[idx_batch].c_str(), &end_b, 10);
        if (!end_b || *end_b != '\0' || bval == 0) continue;
        char* end_u = nullptr;
        double us = std::strtod(f[idx_us].c_str(), &end_u);
        if (!end_u || end_u == f[idx_us].c_str() || us < 0.0) continue;

        const std::string& m = f[idx_method];
        auto& bk = buckets[(size_t)bval];
        if (m == "GPU" || m == "CUDA") {
            bk.gpu_us.push_back(us);
        } else if (m == "EVP1" || m == "CPU1" || m == "CPU") {
            bk.cpu_1t_us.push_back(us);
        } else if (m.rfind("EVP", 0) == 0 || m.rfind("CPU", 0) == 0) {
            bk.cpu_mt_us.push_back(us);
        }
    }

    if (buckets.empty()) return Status::IoError;

    OpCalibration cal{};
    cal.op = OpKind::Sm3Hash;
    cal.msg_bytes_ref = msg_bytes;
    cal.crossover_batch = 0;

    for (const auto& kv : buckets) {
        const auto& bk = kv.second;
        if (bk.gpu_us.empty()) continue;
        const auto& cpu_vec = !bk.cpu_mt_us.empty() ? bk.cpu_mt_us : bk.cpu_1t_us;
        if (cpu_vec.empty()) continue;
        CalibrationPoint pt{};
        pt.batch = kv.first;
        double dummy_p95 = 0.0;
        compute_med_p95(cpu_vec, pt.cpu_p50_us, dummy_p95);
        compute_med_p95(bk.gpu_us, pt.gpu_p50_us, pt.gpu_p95_us);
        cal.points.push_back(pt);
    }
    if (cal.points.empty()) return Status::IoError;

    if (!detected_gpu.empty()) gpu_name = detected_gpu;
    cpu_threads = detected_threads;
    upsert(cal);
    return Status::Ok;
}

DynamicDispatcher::DynamicDispatcher() {
    auto dev = BackendSelector::query_device(BackendType::Cuda);
    if (dev.available) {
        profile_.gpu_name = dev.name;
        profile_.compute_cap = std::to_string(dev.compute_major) + "." + std::to_string(dev.compute_minor);
        profile_.sm_count = dev.sm_count;
    } else {
        profile_.gpu_name = "none";
        profile_.compute_cap = "0.0";
        profile_.sm_count = 0;
    }
    unsigned hw_threads = std::thread::hardware_concurrency();
    profile_.cpu_threads = hw_threads > 0 ? (int)hw_threads : 1;

    const char* env_file = std::getenv("OPENSMX_CALIBRATION_FILE");
    if (env_file && env_file[0]) {
        (void)profile_.load_json(env_file);
    }
}

DynamicDispatcher::DynamicDispatcher(const CalibrationProfile& profile)
    : profile_(profile) {}

Status DynamicDispatcher::load_profile(const std::string& json_path) {
    return profile_.load_json(json_path);
}

Status DynamicDispatcher::save_profile(const std::string& json_path) const {
    return profile_.save_json(json_path);
}

Status DynamicDispatcher::import_paired_sm3_csv(const std::string& csv_path, size_t msg_bytes) {
    return profile_.import_paired_sm3_csv(csv_path, msg_bytes);
}

void DynamicDispatcher::set_profile(const CalibrationProfile& profile) {
    profile_ = profile;
}

DispatchDecision DynamicDispatcher::select(OpKind op, size_t batch_size, size_t total_payload_bytes,
                                           const DispatchConstraints& constraints) const {
    DispatchDecision dec{};
    const bool cuda_avail = BackendSelector::is_available(BackendType::Cuda);
    const OpCalibration* cal = profile_.find(op);

    double est_cpu_p50 = 0.0, est_gpu_p50 = 0.0, est_gpu_p95 = 0.0;
    bool have_cal = (cal != nullptr && !cal->points.empty());
    size_t threshold = default_crossover_threshold(op);

    if (have_cal) {
        interpolate_curve(cal->points, batch_size, est_cpu_p50, est_gpu_p50, est_gpu_p95);
        // Scale SM3 time estimates when average message size differs from reference message size.
        if (op == OpKind::Sm3Hash && batch_size > 0 && total_payload_bytes > 0 && cal->msg_bytes_ref > 0) {
            double avg_msg = (double)total_payload_bytes / (double)batch_size;
            double ratio = avg_msg / (double)cal->msg_bytes_ref;
            if (std::fabs(ratio - 1.0) > 1e-6) {
                double launch_floor = cal->points.front().gpu_p50_us;
                double gpu_var_p50 = std::max(0.0, est_gpu_p50 - launch_floor);
                double gpu_var_p95 = std::max(0.0, est_gpu_p95 - launch_floor);
                est_cpu_p50 *= std::max(0.1, ratio);
                est_gpu_p50 = launch_floor + gpu_var_p50 * std::max(0.1, ratio);
                est_gpu_p95 = launch_floor + gpu_var_p95 * std::max(0.1, ratio);
            }
        }
        threshold = cal->crossover_batch;
        if (threshold == 0) {
            for (const auto& p : cal->points) {
                if (p.gpu_p50_us <= p.cpu_p50_us) {
                    threshold = p.batch;
                    break;
                }
            }
        }
    }
    dec.threshold_batch = threshold;

    // 1. Explicit backend override
    if (constraints.force_backend == BackendType::Cpu) {
        dec.backend = BackendType::Cpu;
        dec.estimated_p50_us = est_cpu_p50;
        dec.estimated_p95_us = est_cpu_p50;
        dec.meets_budget = (constraints.max_p95_us <= 0.0) || !have_cal || (est_cpu_p50 <= constraints.max_p95_us);
        dec.reason = "forced CPU backend";
        return dec;
    }
    if (constraints.force_backend == BackendType::Cuda) {
        if (cuda_avail) {
            dec.backend = BackendType::Cuda;
            dec.estimated_p50_us = est_gpu_p50 + constraints.estimated_queue_wait_us;
            dec.estimated_p95_us = est_gpu_p95 + constraints.estimated_queue_wait_us;
            dec.meets_budget = (constraints.max_p95_us <= 0.0) || !have_cal
                            || (dec.estimated_p95_us <= constraints.max_p95_us);
            dec.reason = "forced CUDA backend";
            return dec;
        }
        dec.backend = BackendType::Cpu;
        dec.estimated_p50_us = est_cpu_p50;
        dec.estimated_p95_us = est_cpu_p50;
        dec.meets_budget = false;
        dec.reason = "CUDA forced but unavailable; falling back to CPU";
        return dec;
    }

    // 2. CUDA unavailable -> CPU
    if (!cuda_avail) {
        dec.backend = BackendType::Cpu;
        dec.estimated_p50_us = est_cpu_p50;
        dec.estimated_p95_us = est_cpu_p50;
        dec.meets_budget = (constraints.max_p95_us <= 0.0) || !have_cal || (est_cpu_p50 <= constraints.max_p95_us);
        dec.reason = "CUDA backend unavailable";
        return dec;
    }

    // 3. Empty batch -> CPU (no GPU launch overhead)
    if (batch_size == 0) {
        dec.backend = BackendType::Cpu;
        dec.meets_budget = true;
        dec.reason = "empty batch";
        return dec;
    }

    // 4. Calibrated curve routing (with optional p95 + queue-wait budget)
    if (have_cal) {
        double gpu_total_p50 = est_gpu_p50 + constraints.estimated_queue_wait_us;
        double gpu_total_p95 = est_gpu_p95 + constraints.estimated_queue_wait_us;
        bool gpu_faster = (est_gpu_p50 <= est_cpu_p50);

        if (constraints.max_p95_us > 0.0) {
            bool gpu_fits = (gpu_total_p95 <= constraints.max_p95_us);
            bool cpu_fits = (est_cpu_p50 <= constraints.max_p95_us);
            if (gpu_faster && gpu_fits) {
                dec.backend = BackendType::Cuda;
                dec.meets_budget = true;
                dec.estimated_p50_us = gpu_total_p50;
                dec.estimated_p95_us = gpu_total_p95;
                dec.reason = "calibrated GPU faster and within p95 budget";
                return dec;
            }
            if (!gpu_faster && cpu_fits) {
                dec.backend = BackendType::Cpu;
                dec.meets_budget = true;
                dec.estimated_p50_us = est_cpu_p50;
                dec.estimated_p95_us = est_cpu_p50;
                dec.reason = "below calibrated GPU crossover and within p95 budget";
                return dec;
            }
            if (cpu_fits) {
                dec.backend = BackendType::Cpu;
                dec.meets_budget = true;
                dec.estimated_p50_us = est_cpu_p50;
                dec.estimated_p95_us = est_cpu_p50;
                dec.reason = "GPU exceeds p95 budget; routed to CPU";
                return dec;
            }
            if (gpu_fits) {
                dec.backend = BackendType::Cuda;
                dec.meets_budget = true;
                dec.estimated_p50_us = gpu_total_p50;
                dec.estimated_p95_us = gpu_total_p95;
                dec.reason = "CPU exceeds p95 budget; routed to GPU";
                return dec;
            }
            // Neither meets the tight budget: pick faster option and flag meets_budget = false
            if (gpu_total_p95 <= est_cpu_p50) {
                dec.backend = BackendType::Cuda;
                dec.estimated_p50_us = gpu_total_p50;
                dec.estimated_p95_us = gpu_total_p95;
            } else {
                dec.backend = BackendType::Cpu;
                dec.estimated_p50_us = est_cpu_p50;
                dec.estimated_p95_us = est_cpu_p50;
            }
            dec.meets_budget = false;
            dec.reason = "p95 budget exceeded; split batch via recommend_max_batch()";
            return dec;
        }

        if (gpu_faster) {
            dec.backend = BackendType::Cuda;
            dec.meets_budget = true;
            dec.estimated_p50_us = gpu_total_p50;
            dec.estimated_p95_us = gpu_total_p95;
            dec.reason = "above calibrated GPU crossover";
        } else {
            dec.backend = BackendType::Cpu;
            dec.meets_budget = true;
            dec.estimated_p50_us = est_cpu_p50;
            dec.estimated_p95_us = est_cpu_p50;
            dec.reason = "below calibrated GPU crossover";
        }
        return dec;
    }

    // 5. Conservative uncalibrated defaults
    bool use_gpu = (batch_size >= threshold);
    if (op == OpKind::Sm3Hash && total_payload_bytes >= 512u * 1024u && batch_size >= 64u) {
        use_gpu = true;
    }
    dec.backend = use_gpu ? BackendType::Cuda : BackendType::Cpu;
    dec.meets_budget = true;
    dec.reason = use_gpu
        ? "above default uncalibrated threshold (run opensmx_calibrate for per-machine profile)"
        : "below default uncalibrated threshold (run opensmx_calibrate for per-machine profile)";
    return dec;
}

size_t DynamicDispatcher::recommend_max_batch(OpKind op, double max_p95_us, double queue_wait_us) const {
    if (max_p95_us <= 0.0) return 0;
    const OpCalibration* cal = profile_.find(op);
    if (!cal || cal->points.empty()) return 0;

    size_t best = 0;
    for (const auto& pt : cal->points) {
        bool gpu_wins = (pt.cpu_p50_us <= 0.0) || (pt.gpu_p50_us <= pt.cpu_p50_us);
        bool fits = (pt.gpu_p95_us + queue_wait_us) <= max_p95_us;
        if (gpu_wins && fits && pt.batch > best) {
            best = pt.batch;
        }
    }
    return best;
}

} // namespace guomi
