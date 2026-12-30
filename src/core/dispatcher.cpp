#include "guomi_gpu/dispatcher.h"
#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <map>
#include <set>
#include <sstream>
#include <thread>
#include <tuple>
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

std::string to_lower_ascii(const std::string& s) {
    std::string out;
    out.reserve(s.size());
    for (unsigned char c : s) out += (char)std::tolower(c);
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

// Strict RFC 8259 JSON reader for CalibrationProfile schema v1.
struct JsonReader {
    const std::string& s;
    size_t pos = 0;

    void skip_ws() {
        while (pos < s.size() && (s[pos] == ' ' || s[pos] == '\t' || s[pos] == '\r' || s[pos] == '\n')) {
            ++pos;
        }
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
            unsigned char uc = (unsigned char)s[pos++];
            if (uc == '"') return true;
            if (uc < 0x20u) return false;
            if (uc == '\\') {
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
                        for (int k = 0; k < 4; ++k) {
                            if (!std::isxdigit((unsigned char)s[pos + k])) return false;
                        }
                        pos += 4;
                        out += '?';
                        break;
                    default: return false;
                }
            } else {
                out += (char)uc;
            }
        }
        return false;
    }

    // Strict JSON number parser (rejects NaN, Inf, leading '+', hex, etc.)
    bool parse_finite_number(double& out) {
        skip_ws();
        size_t start = pos;
        if (pos >= s.size()) return false;
        if (s[pos] == '-') ++pos;
        if (pos >= s.size()) return false;
        if (s[pos] == '0') {
            ++pos;
            if (pos < s.size() && std::isdigit((unsigned char)s[pos])) return false;
        } else if (std::isdigit((unsigned char)s[pos])) {
            while (pos < s.size() && std::isdigit((unsigned char)s[pos])) ++pos;
        } else {
            return false;
        }
        if (pos < s.size() && s[pos] == '.') {
            ++pos;
            if (pos >= s.size() || !std::isdigit((unsigned char)s[pos])) return false;
            while (pos < s.size() && std::isdigit((unsigned char)s[pos])) ++pos;
        }
        if (pos < s.size() && (s[pos] == 'e' || s[pos] == 'E')) {
            ++pos;
            if (pos < s.size() && (s[pos] == '+' || s[pos] == '-')) ++pos;
            if (pos >= s.size() || !std::isdigit((unsigned char)s[pos])) return false;
            while (pos < s.size() && std::isdigit((unsigned char)s[pos])) ++pos;
        }
        std::string tok = s.substr(start, pos - start);
        char* end = nullptr;
        double v = std::strtod(tok.c_str(), &end);
        if (!end || *end != '\0' || !std::isfinite(v)) return false;
        out = v;
        return true;
    }

    // Strict JSON integer parser (rejects floats such as 1.5 or 1.0 or scientific notation)
    bool parse_strict_int64(int64_t& out) {
        skip_ws();
        size_t start = pos;
        if (pos >= s.size()) return false;
        if (s[pos] == '-') ++pos;
        if (pos >= s.size()) return false;
        if (s[pos] == '0') {
            ++pos;
            if (pos < s.size() && std::isdigit((unsigned char)s[pos])) return false;
        } else if (std::isdigit((unsigned char)s[pos])) {
            while (pos < s.size() && std::isdigit((unsigned char)s[pos])) ++pos;
        } else {
            return false;
        }
        // Reject fractional or exponent suffixes on integer fields
        if (pos < s.size() && (s[pos] == '.' || s[pos] == 'e' || s[pos] == 'E')) return false;
        std::string tok = s.substr(start, pos - start);
        char* end = nullptr;
        long long v = std::strtoll(tok.c_str(), &end, 10);
        if (!end || *end != '\0') return false;
        out = (int64_t)v;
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
        return parse_finite_number(num);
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

bool parse_strict_positive_double(const std::string& tok, double& out) {
    if (tok.empty()) return false;
    // Reject leading/trailing whitespace or non-finite tokens (nan/inf)
    for (unsigned char c : tok) {
        if (std::isspace(c)) return false;
    }
    char* end = nullptr;
    double v = std::strtod(tok.c_str(), &end);
    if (!end || *end != '\0' || !std::isfinite(v) || v <= 0.0) return false;
    out = v;
    return true;
}

bool parse_strict_int(const std::string& tok, int& out) {
    if (tok.empty()) return false;
    for (size_t i = 0; i < tok.size(); ++i) {
        if (i == 0 && tok[i] == '-') continue;
        if (!std::isdigit((unsigned char)tok[i])) return false;
    }
    char* end = nullptr;
    long v = std::strtol(tok.c_str(), &end, 10);
    if (!end || *end != '\0') return false;
    out = (int)v;
    return true;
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
        case OpKind::Sm3Hmac:      return 512u;
        case OpKind::Sm4Gcm:       return 4096u; // 64 KiB (16B blocks)
    }
    return 512u;
}

void interpolate_curve(const std::vector<CalibrationPoint>& pts, size_t batch,
                       double& cpu_p50, double& cpu_p95,
                       double& gpu_p50, double& gpu_p95) {
    if (pts.empty()) {
        cpu_p50 = cpu_p95 = gpu_p50 = gpu_p95 = 0.0;
        return;
    }
    if (pts.size() == 1 || batch <= pts.front().batch) {
        double ratio = (pts.front().batch > 0 && batch < pts.front().batch)
                     ? (double)batch / (double)pts.front().batch
                     : 1.0;
        cpu_p50 = pts.front().cpu_p50_us * ratio;
        cpu_p95 = pts.front().cpu_p95_us * ratio;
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
            double slope_c50 = std::max(0.0, (b.cpu_p50_us - a.cpu_p50_us) / db);
            double slope_c95 = std::max(0.0, (b.cpu_p95_us - a.cpu_p95_us) / db);
            double slope_g50 = std::max(0.0, (b.gpu_p50_us - a.gpu_p50_us) / db);
            double slope_g95 = std::max(0.0, (b.gpu_p95_us - a.gpu_p95_us) / db);
            cpu_p50 = b.cpu_p50_us + slope_c50 * extra;
            cpu_p95 = (b.cpu_p95_us > 0.0 && a.cpu_p95_us > 0.0) ? (b.cpu_p95_us + slope_c95 * extra) : 0.0;
            gpu_p50 = b.gpu_p50_us + slope_g50 * extra;
            gpu_p95 = b.gpu_p95_us + slope_g95 * extra;
        } else {
            double scale = (b.batch > 0) ? (double)batch / (double)b.batch : 1.0;
            cpu_p50 = b.cpu_p50_us * scale;
            cpu_p95 = b.cpu_p95_us * scale;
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
                cpu_p95 = a.cpu_p95_us;
                gpu_p50 = a.gpu_p50_us;
                gpu_p95 = a.gpu_p95_us;
                return;
            }
            if (batch == b.batch) {
                cpu_p50 = b.cpu_p50_us;
                cpu_p95 = b.cpu_p95_us;
                gpu_p50 = b.gpu_p50_us;
                gpu_p95 = b.gpu_p95_us;
                return;
            }
            double t = (double)(batch - a.batch) / (double)(b.batch - a.batch);
            cpu_p50 = a.cpu_p50_us + t * (b.cpu_p50_us - a.cpu_p50_us);
            cpu_p95 = (a.cpu_p95_us > 0.0 && b.cpu_p95_us > 0.0)
                    ? (a.cpu_p95_us + t * (b.cpu_p95_us - a.cpu_p95_us))
                    : 0.0;
            gpu_p50 = a.gpu_p50_us + t * (b.gpu_p50_us - a.gpu_p50_us);
            gpu_p95 = a.gpu_p95_us + t * (b.gpu_p95_us - a.gpu_p95_us);
            return;
        }
    }
    cpu_p50 = pts.back().cpu_p50_us;
    cpu_p95 = pts.back().cpu_p95_us;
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
        case OpKind::Sm3Hmac:      return "sm3_hmac";
        case OpKind::Sm4Gcm:       return "sm4_gcm";
    }
    return "unknown";
}

bool parse_op_kind(const std::string& name, OpKind& out) noexcept {
    std::string low = to_lower_ascii(name);
    if (low == "sm3" || low == "sm3_hash")                  { out = OpKind::Sm3Hash;      return true; }
    if (low == "sm3_hmac" || low == "sm3-hmac" || low == "hmac_sm3") { out = OpKind::Sm3Hmac; return true; }
    if (low == "sm4_ctr" || low == "sm4-ctr")               { out = OpKind::Sm4Ctr;       return true; }
    if (low == "sm4_ecb" || low == "sm4-ecb")               { out = OpKind::Sm4Ecb;       return true; }
    if (low == "sm4_gcm" || low == "sm4-gcm")               { out = OpKind::Sm4Gcm;       return true; }
    if (low == "sm2_sign" || low == "sm2-sign")             { out = OpKind::Sm2Sign;      return true; }
    if (low == "sm2_verify" || low == "sm2-verify")         { out = OpKind::Sm2Verify;    return true; }
    if (low == "sm9_ibs_sign" || low == "sm9-ibs-sign")     { out = OpKind::Sm9IbsSign;   return true; }
    if (low == "sm9_ibs_verify" || low == "sm9-ibs-verify") { out = OpKind::Sm9IbsVerify; return true; }
    if (low == "sm9_ibe_encap" || low == "sm9-ibe-encap")   { out = OpKind::Sm9IbeEncap;  return true; }
    if (low == "sm9_ibe_decap" || low == "sm9-ibe-decap")   { out = OpKind::Sm9IbeDecap;  return true; }
    return false;
}

const OpCalibration* CalibrationProfile::find(OpKind op, const std::string& cpu_backend) const noexcept {
    if (!cpu_backend.empty()) {
        for (const auto& c : ops) {
            if (c.op == op && c.cpu_backend == cpu_backend) return &c;
        }
        return nullptr;
    }
    // Prefer built-in runtime curve when caller did not filter cpu_backend
    for (const auto& c : ops) {
        if (c.op == op && c.cpu_backend == "builtin_cpu_1t") return &c;
    }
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
        if (existing.op == sorted.op && existing.cpu_backend == sorted.cpu_backend) {
            existing = std::move(sorted);
            return;
        }
    }
    ops.push_back(std::move(sorted));
}

Status CalibrationProfile::save_json(const std::string& path) const {
    if (path.empty()) return Status::InvalidArg;
    // Validate finite numbers before opening/truncating output file
    for (const auto& c : ops) {
        for (const auto& p : c.points) {
            if (!std::isfinite(p.cpu_p50_us) || !std::isfinite(p.cpu_p95_us) ||
                !std::isfinite(p.gpu_p50_us) || !std::isfinite(p.gpu_p95_us)) {
                return Status::InvalidArg;
            }
        }
    }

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
        ofs << "      \"cpu_backend\": \"" << json_escape(c.cpu_backend) << "\",\n";
        ofs << "      \"gpu_path\": \"" << json_escape(c.gpu_path) << "\",\n";
        ofs << "      \"cpu_threads\": " << c.cpu_threads << ",\n";
        ofs << "      \"points\": [\n";
        for (size_t j = 0; j < c.points.size(); ++j) {
            const auto& p = c.points[j];
            char line[320];
            std::snprintf(line, sizeof(line),
                          "        {\"batch\": %zu, \"cpu_p50_us\": %.3f, \"cpu_p95_us\": %.3f, \"gpu_p50_us\": %.3f, \"gpu_p95_us\": %.3f}%s\n",
                          p.batch, p.cpu_p50_us, p.cpu_p95_us, p.gpu_p50_us, p.gpu_p95_us,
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
    bool has_ops = false;

    if (!r.peek('}')) {
        while (true) {
            std::string key;
            if (!r.parse_string(key) || !r.consume(':')) return Status::IoError;
            if (key == "schema_version") {
                int64_t v = 0;
                if (!r.parse_strict_int64(v)) return Status::IoError;
                parsed.schema_version = (int)v;
                has_schema = true;
            } else if (key == "gpu_name") {
                if (!r.parse_string(parsed.gpu_name)) return Status::IoError;
            } else if (key == "compute_cap") {
                if (!r.parse_string(parsed.compute_cap)) return Status::IoError;
            } else if (key == "host_label") {
                if (!r.parse_string(parsed.host_label)) return Status::IoError;
            } else if (key == "sm_count") {
                int64_t v = 0;
                if (!r.parse_strict_int64(v) || v < 0) return Status::IoError;
                parsed.sm_count = (int)v;
            } else if (key == "cpu_threads") {
                int64_t v = 0;
                if (!r.parse_strict_int64(v) || v <= 0) return Status::IoError;
                parsed.cpu_threads = (int)v;
            } else if (key == "ops") {
                has_ops = true;
                std::set<std::pair<int, std::string>> seen_curves;
                if (!r.consume('[')) return Status::IoError;
                if (!r.peek(']')) {
                    while (true) {
                        if (!r.consume('{')) return Status::IoError;
                        OpCalibration cal{};
                        bool have_op = false;
                        bool have_points = false;
                        std::set<size_t> seen_batches;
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
                                    int64_t v = 0;
                                    if (!r.parse_strict_int64(v) || v < 0) return Status::IoError;
                                    cal.crossover_batch = (size_t)v;
                                } else if (ok == "msg_bytes_ref") {
                                    int64_t v = 0;
                                    if (!r.parse_strict_int64(v) || v < 0) return Status::IoError;
                                    cal.msg_bytes_ref = (size_t)v;
                                } else if (ok == "cpu_backend") {
                                    if (!r.parse_string(cal.cpu_backend)) return Status::IoError;
                                } else if (ok == "gpu_path") {
                                    if (!r.parse_string(cal.gpu_path)) return Status::IoError;
                                } else if (ok == "cpu_threads") {
                                    int64_t v = 0;
                                    if (!r.parse_strict_int64(v) || v <= 0) return Status::IoError;
                                    cal.cpu_threads = (int)v;
                                } else if (ok == "points") {
                                    have_points = true;
                                    if (!r.consume('[')) return Status::IoError;
                                    if (!r.peek(']')) {
                                        while (true) {
                                            if (!r.consume('{')) return Status::IoError;
                                            CalibrationPoint pt{};
                                            bool has_batch = false, has_c50 = false, has_c95 = false,
                                                 has_g50 = false, has_g95 = false;
                                            if (!r.peek('}')) {
                                                while (true) {
                                                    std::string pk;
                                                    if (!r.parse_string(pk) || !r.consume(':')) return Status::IoError;
                                                    if (pk == "batch") {
                                                        int64_t v = 0;
                                                        if (!r.parse_strict_int64(v) || v <= 0) return Status::IoError;
                                                        pt.batch = (size_t)v;
                                                        has_batch = true;
                                                    } else if (pk == "cpu_p50_us") {
                                                        double v = 0.0;
                                                        if (!r.parse_finite_number(v) || v <= 0.0) return Status::IoError;
                                                        pt.cpu_p50_us = v;
                                                        has_c50 = true;
                                                    } else if (pk == "cpu_p95_us") {
                                                        double v = 0.0;
                                                        if (!r.parse_finite_number(v) || v <= 0.0) return Status::IoError;
                                                        pt.cpu_p95_us = v;
                                                        has_c95 = true;
                                                    } else if (pk == "gpu_p50_us") {
                                                        double v = 0.0;
                                                        if (!r.parse_finite_number(v) || v <= 0.0) return Status::IoError;
                                                        pt.gpu_p50_us = v;
                                                        has_g50 = true;
                                                    } else if (pk == "gpu_p95_us") {
                                                        double v = 0.0;
                                                        if (!r.parse_finite_number(v) || v <= 0.0) return Status::IoError;
                                                        pt.gpu_p95_us = v;
                                                        has_g95 = true;
                                                    } else {
                                                        if (!r.skip_value()) return Status::IoError;
                                                    }
                                                    if (r.consume('}')) break;
                                                    if (!r.consume(',')) return Status::IoError;
                                                }
                                            } else {
                                                r.consume('}');
                                            }
                                            if (!has_batch || !has_c50 || !has_g50 || !has_g95) return Status::IoError;
                                            if (pt.gpu_p95_us + 1e-9 < pt.gpu_p50_us) return Status::IoError;
                                            if (has_c95 && pt.cpu_p95_us + 1e-9 < pt.cpu_p50_us) return Status::IoError;
                                            if (!seen_batches.insert(pt.batch).second) return Status::IoError;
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
                        if (!have_op || !have_points || cal.points.empty()) return Status::IoError;
                        if (!seen_curves.insert({(int)cal.op, cal.cpu_backend}).second) return Status::IoError;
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

    // Reject trailing non-whitespace tokens after root JSON object
    r.skip_ws();
    if (r.pos != text.size()) return Status::IoError;
    if (!has_schema || parsed.schema_version != 1) return Status::IoError;
    if (!has_ops || parsed.ops.empty()) return Status::IoError;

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
    int idx_gpu = -1, idx_threads = -1, idx_proc = -1, idx_batch = -1,
        idx_rep = -1, idx_pos = -1, idx_method = -1, idx_us = -1;
    for (int i = 0; i < (int)cols.size(); ++i) {
        if (cols[i] == "gpu") idx_gpu = i;
        else if (cols[i] == "threads") idx_threads = i;
        else if (cols[i] == "process") idx_proc = i;
        else if (cols[i] == "batch") idx_batch = i;
        else if (cols[i] == "rep") idx_rep = i;
        else if (cols[i] == "position") idx_pos = i;
        else if (cols[i] == "method") idx_method = i;
        else if (cols[i] == "us") idx_us = i;
    }
    if (idx_batch < 0 || idx_method < 0 || idx_us < 0) return Status::IoError;
    const size_t expected_cols = cols.size();
    const bool has_pairing_keys = (idx_proc >= 0 && idx_rep >= 0 && idx_pos >= 0);
    if (!has_pairing_keys && (idx_proc >= 0 || idx_rep >= 0 || idx_pos >= 0)) return Status::IoError;

    struct Bucket {
        std::vector<double> gpu_us;
        std::vector<double> cpu_mt_us;
        std::vector<double> cpu_1t_us;
    };
    std::map<size_t, Bucket> buckets;
    std::string detected_gpu;
    int detected_threads = -1;
    std::string detected_mt_method;

    // Pairing integrity maps: (process, batch, rep) -> set of methods & positions
    using TrialKey = std::tuple<int, size_t, int>;
    std::map<TrialKey, std::set<std::string>> trial_methods;
    std::map<TrialKey, std::set<int>> trial_positions;

    std::string line;
    while (std::getline(ifs, line)) {
        if (line.empty() || line == "\r") continue;
        auto f = split_csv_line(line);
        if (f.size() != expected_cols) return Status::IoError;

        // Single-device consistency check
        if (idx_gpu >= 0) {
            if (f[idx_gpu].empty()) return Status::IoError;
            if (detected_gpu.empty()) detected_gpu = f[idx_gpu];
            else if (detected_gpu != f[idx_gpu]) return Status::IoError; // mixed GPU rejected!
        }

        // Single-thread-count consistency check
        if (idx_threads >= 0) {
            int t = 0;
            if (!parse_strict_int(f[idx_threads], t) || t <= 0) return Status::IoError;
            if (detected_threads < 0) detected_threads = t;
            else if (detected_threads != t) return Status::IoError; // mixed thread count rejected!
        }

        // Strict positive integer batch & finite positive latency
        int batch_int = 0;
        if (!parse_strict_int(f[idx_batch], batch_int) || batch_int <= 0) return Status::IoError;
        size_t bval = (size_t)batch_int;

        double us = 0.0;
        if (!parse_strict_positive_double(f[idx_us], us)) return Status::IoError;

        const std::string& m = f[idx_method];
        if (m.empty()) return Status::IoError;

        if (has_pairing_keys) {
            int proc = 0, rep = 0, pos = 0;
            if (!parse_strict_int(f[idx_proc], proc) || proc <= 0) return Status::IoError;
            if (!parse_strict_int(f[idx_rep], rep) || rep < 0) return Status::IoError;
            if (!parse_strict_int(f[idx_pos], pos) || pos < 0) return Status::IoError;
            TrialKey tk{proc, bval, rep};
            if (!trial_methods[tk].insert(m).second) return Status::IoError; // duplicate method in trial!
            if (!trial_positions[tk].insert(pos).second) return Status::IoError; // duplicate position in trial!
        }

        auto& bk = buckets[bval];
        if (m == "GPU" || m == "CUDA") {
            bk.gpu_us.push_back(us);
        } else if (m == "EVP1" || m == "CPU1" || m == "CPU") {
            bk.cpu_1t_us.push_back(us);
        } else if (m.rfind("EVP", 0) == 0 || m.rfind("CPU", 0) == 0) {
            int suffix_threads = 0;
            if (!parse_strict_int(m.substr(3), suffix_threads) || suffix_threads <= 1) return Status::IoError;
            if (detected_mt_method.empty()) detected_mt_method = m;
            else if (detected_mt_method != m) return Status::IoError; // mixed EVP4/EVP8 rejected!
            bk.cpu_mt_us.push_back(us);
        } else {
            return Status::IoError; // unknown method column
        }
    }

    // Require at least 2 distinct batch points for a meaningful curve
    if (buckets.size() < 2u) return Status::IoError;

    // Validate uniform method set across every paired trial (catches dropped rows / incomplete triples)
    if (has_pairing_keys) {
        if (trial_methods.empty()) return Status::IoError;
        const auto& ref_methods = trial_methods.begin()->second;
        if (ref_methods.size() < 2u) return Status::IoError;
        for (const auto& kv : trial_methods) {
            if (kv.second != ref_methods) return Status::IoError;
        }
        for (const auto& kv : trial_positions) {
            if (kv.second.size() != ref_methods.size()) return Status::IoError;
            for (int p = 0; p < (int)ref_methods.size(); ++p) {
                if (kv.second.count(p) != 1u) return Status::IoError;
            }
        }
    }

    OpCalibration cal{};
    cal.op = OpKind::Sm3Hash;
    cal.msg_bytes_ref = msg_bytes;
    cal.crossover_batch = 0;
    cal.gpu_path = "legacy_cuda";
    const bool use_mt = !detected_mt_method.empty();
    if (use_mt && detected_threads > 0 &&
        detected_mt_method != "EVP" + std::to_string(detected_threads) &&
        detected_mt_method != "CPU" + std::to_string(detected_threads)) {
        return Status::IoError;
    }
    cal.cpu_backend = use_mt ? ("external_" + to_lower_ascii(detected_mt_method)) : "external_evp1";
    cal.cpu_threads = (use_mt && detected_threads > 0) ? detected_threads : 1;

    for (const auto& kv : buckets) {
        const auto& bk = kv.second;
        const auto& cpu_vec = use_mt ? bk.cpu_mt_us : bk.cpu_1t_us;
        if (bk.gpu_us.empty() || cpu_vec.empty()) return Status::IoError;
        if (bk.gpu_us.size() != cpu_vec.size()) return Status::IoError;
        CalibrationPoint pt{};
        pt.batch = kv.first;
        compute_med_p95(cpu_vec, pt.cpu_p50_us, pt.cpu_p95_us);
        compute_med_p95(bk.gpu_us, pt.gpu_p50_us, pt.gpu_p95_us);
        cal.points.push_back(pt);
    }
    if (cal.points.size() < 2u) return Status::IoError;

    // A single profile carries one device identity; refuse cross-device merge/relabeling.
    if (!ops.empty() && (detected_gpu.empty() || gpu_name != detected_gpu)) {
        return Status::InvalidArg;
    }

    // Preserve hardware metadata honesty: never pair an imported GPU name with a DIFFERENT local GPU's CC/SMs!
    if (!detected_gpu.empty()) {
        auto local_dev = BackendSelector::query_device(BackendSelector::primary_gpu_backend());
        if (local_dev.available && local_dev.name == detected_gpu) {
            gpu_name = detected_gpu;
            compute_cap = std::to_string(local_dev.compute_major) + "." + std::to_string(local_dev.compute_minor);
            sm_count = local_dev.sm_count;
        } else {
            gpu_name = detected_gpu;
            compute_cap = "unknown";
            sm_count = 0;
        }
    }
    cpu_threads = (detected_threads > 0) ? detected_threads : 1;
    upsert(cal);
    return Status::Ok;
}

const char* DynamicDispatcher::workspace_path() noexcept {
    switch (BackendSelector::primary_gpu_backend()) {
        case BackendType::Cann: return "workspace_cann";
        case BackendType::Maca: return "workspace_maca";
#ifdef GUOMI_ENABLE_KUDA
        case BackendType::Kuda: return "workspace_kuda";
#endif
        default:                return "workspace_cuda";
    }
}

DynamicDispatcher::DynamicDispatcher() {
    auto dev = BackendSelector::query_device(BackendSelector::primary_gpu_backend());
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
    const auto gpu_backend = BackendSelector::primary_gpu_backend();
    const auto requested = BackendSelector::parse_env_or_default(constraints.force_backend);
    const auto local_dev = requested == BackendType::Auto || requested == gpu_backend
        ? BackendSelector::query_device(gpu_backend) : DeviceInfo{};
    const bool gpu_available = local_dev.available;

    // Resolve curve respecting execution-path provenance (`expected_cpu_backend`).
    const OpCalibration* cal_exact = profile_.find(op, constraints.expected_cpu_backend);
    const OpCalibration* cal_any   = cal_exact ? cal_exact : profile_.find(op);

    bool cpu_path_matches = false;
    if (cal_exact && !cal_exact->points.empty()) {
        if (constraints.expected_cpu_backend.empty()) {
            cpu_path_matches = true;
        } else {
            cpu_path_matches = (cal_exact->cpu_backend == constraints.expected_cpu_backend);
        }
    }

    // Require an explicit, matching local GPU identity before trusting GPU latency estimates.
    const bool gpu_device_matches = gpu_available && cal_any && !cal_any->points.empty() &&
                                    !profile_.gpu_name.empty() && profile_.gpu_name == local_dev.name;

    double est_cpu_p50 = 0.0, est_cpu_p95 = 0.0, est_gpu_p50 = 0.0, est_gpu_p95 = 0.0;
    const OpCalibration* cal = cal_any;
    bool have_cal = (cal != nullptr && !cal->points.empty());
    size_t threshold = default_crossover_threshold(op);

    if (have_cal) {
        interpolate_curve(cal->points, batch_size, est_cpu_p50, est_cpu_p95, est_gpu_p50, est_gpu_p95);
        // Scale SM3/SM3-HMAC time estimates when average message size differs from reference message size.
        if ((op == OpKind::Sm3Hash || op == OpKind::Sm3Hmac) && batch_size > 0 && total_payload_bytes > 0 && cal->msg_bytes_ref > 0) {
            double avg_msg = (double)total_payload_bytes / (double)batch_size;
            double ratio = avg_msg / (double)cal->msg_bytes_ref;
            if (std::fabs(ratio - 1.0) > 1e-6) {
                double scale = std::max(0.1, ratio);
                double launch_floor = cal->points.front().gpu_p50_us;
                double gpu_var_p50 = std::max(0.0, est_gpu_p50 - launch_floor);
                double gpu_var_p95 = std::max(0.0, est_gpu_p95 - launch_floor);
                est_cpu_p50 *= scale;
                est_cpu_p95 *= scale;
                est_gpu_p50 = launch_floor + gpu_var_p50 * scale;
                est_gpu_p95 = launch_floor + gpu_var_p95 * scale;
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

    const bool cpu_p95_known = cpu_path_matches && (est_cpu_p95 > 0.0);
    // Built-in paths require the exact runtime. Custom callers may use their own path tags.
    const bool gpu_path_matches = gpu_device_matches &&
        (cal->gpu_path == workspace_path() ||
         (constraints.expected_cpu_backend != "builtin_cpu_1t" && cal->gpu_path.rfind("workspace_", 0) != 0));
    const bool gpu_p95_known = gpu_path_matches && (est_gpu_p95 > 0.0);
    const bool budget_active = (constraints.max_p95_us > 0.0);

    // 1. Explicit backend override
    if (requested == BackendType::Cpu) {
        dec.backend = BackendType::Cpu;
        dec.estimated_p50_us = cpu_path_matches ? est_cpu_p50 : 0.0;
        dec.estimated_p95_us = cpu_p95_known ? est_cpu_p95 : 0.0;
        dec.meets_budget = !budget_active || (cpu_p95_known && est_cpu_p95 <= constraints.max_p95_us);
        dec.reason = cpu_path_matches ? "forced CPU backend"
                                      : "forced CPU backend (no matching CPU calibration curve)";
        return dec;
    }
    if (requested != BackendType::Auto) {
        if (gpu_available) {
            dec.backend = gpu_backend;
            dec.estimated_p50_us = gpu_path_matches ? (est_gpu_p50 + constraints.estimated_queue_wait_us) : 0.0;
            dec.estimated_p95_us = gpu_p95_known ? (est_gpu_p95 + constraints.estimated_queue_wait_us) : 0.0;
            dec.meets_budget = !budget_active || (gpu_p95_known && dec.estimated_p95_us <= constraints.max_p95_us);
            dec.reason = gpu_path_matches ? "forced GPU backend"
                                          : "forced GPU backend (no matching local GPU calibration curve)";
            return dec;
        }
        dec.backend = BackendType::Cpu;
        dec.estimated_p50_us = cpu_path_matches ? est_cpu_p50 : 0.0;
        dec.estimated_p95_us = cpu_p95_known ? est_cpu_p95 : 0.0;
        dec.meets_budget = false;
        dec.reason = "requested accelerator unavailable, using CPU";
        return dec;
    }

    // 2. Empty batch -> CPU (trivial no-op)
    if (batch_size == 0) {
        dec.backend = BackendType::Cpu;
        dec.meets_budget = true;
        dec.reason = "empty batch";
        return dec;
    }

    // 3. GPU unavailable -> CPU
    if (!gpu_available) {
        dec.backend = BackendType::Cpu;
        dec.estimated_p50_us = cpu_path_matches ? est_cpu_p50 : 0.0;
        dec.estimated_p95_us = cpu_p95_known ? est_cpu_p95 : 0.0;
        dec.meets_budget = !budget_active || (cpu_p95_known && est_cpu_p95 <= constraints.max_p95_us);
        dec.reason = (!budget_active || dec.meets_budget)
            ? "GPU backend unavailable"
            : (cpu_p95_known ? "GPU unavailable and CPU p95 exceeds budget"
                             : "GPU unavailable and matching CPU p95 calibration is missing");
        return dec;
    }

    // 4. Both CPU & GPU have matching calibrated curves for this execution path & device
    if (cpu_path_matches && gpu_path_matches) {
        double gpu_total_p50 = est_gpu_p50 + constraints.estimated_queue_wait_us;
        double gpu_total_p95 = est_gpu_p95 + constraints.estimated_queue_wait_us;
        bool gpu_faster = (gpu_total_p50 <= est_cpu_p50);

        if (budget_active) {
            bool gpu_fits = gpu_p95_known && (gpu_total_p95 <= constraints.max_p95_us);
            bool cpu_fits = cpu_p95_known && (est_cpu_p95 <= constraints.max_p95_us);
            if (gpu_faster && gpu_fits) {
                dec.backend = gpu_backend;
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
                dec.estimated_p95_us = est_cpu_p95;
                dec.reason = "below calibrated GPU crossover and CPU p95 within budget";
                return dec;
            }
            if (cpu_fits) {
                dec.backend = BackendType::Cpu;
                dec.meets_budget = true;
                dec.estimated_p50_us = est_cpu_p50;
                dec.estimated_p95_us = est_cpu_p95;
                dec.reason = "GPU exceeds p95 budget; routed to CPU";
                return dec;
            }
            if (gpu_fits) {
                dec.backend = gpu_backend;
                dec.meets_budget = true;
                dec.estimated_p50_us = gpu_total_p50;
                dec.estimated_p95_us = gpu_total_p95;
                dec.reason = "CPU p95 exceeds budget; routed to GPU";
                return dec;
            }
            // Neither backend satisfies the p95 budget (or CPU p95 unknown)
            if (gpu_p95_known && (!cpu_p95_known || gpu_total_p95 <= est_cpu_p95)) {
                dec.backend = gpu_backend;
                dec.estimated_p50_us = gpu_total_p50;
                dec.estimated_p95_us = gpu_total_p95;
            } else {
                dec.backend = BackendType::Cpu;
                dec.estimated_p50_us = est_cpu_p50;
                dec.estimated_p95_us = cpu_p95_known ? est_cpu_p95 : 0.0;
            }
            dec.meets_budget = false;
            dec.reason = "p95 budget exceeded; split batch via recommend_max_batch()";
            return dec;
        }

        if (gpu_faster) {
            dec.backend = gpu_backend;
            dec.meets_budget = true;
            dec.estimated_p50_us = gpu_total_p50;
            dec.estimated_p95_us = gpu_total_p95;
            dec.reason = "above calibrated GPU crossover";
        } else {
            dec.backend = BackendType::Cpu;
            dec.meets_budget = true;
            dec.estimated_p50_us = est_cpu_p50;
            dec.estimated_p95_us = cpu_p95_known ? est_cpu_p95 : 0.0;
            dec.reason = "below calibrated GPU crossover";
        }
        return dec;
    }

    // 5. Partial calibration (e.g. external EVP8 CSV loaded on local GPU, invoked from built-in 1t CPU executor)
    if (gpu_device_matches && !cpu_path_matches) {
        double gpu_total_p50 = est_gpu_p50 + constraints.estimated_queue_wait_us;
        double gpu_total_p95 = est_gpu_p95 + constraints.estimated_queue_wait_us;
        if (budget_active) {
            if (gpu_p95_known && gpu_total_p95 <= constraints.max_p95_us) {
                dec.backend = gpu_backend;
                dec.meets_budget = true;
                dec.estimated_p50_us = gpu_total_p50;
                dec.estimated_p95_us = gpu_total_p95;
                dec.reason = "CPU backend curve mismatched; routed to calibrated GPU within p95 budget";
                return dec;
            }
            dec.backend = (batch_size >= threshold) ? gpu_backend : BackendType::Cpu;
            dec.estimated_p50_us = (dec.backend == gpu_backend && gpu_path_matches) ? gpu_total_p50 : 0.0;
            dec.estimated_p95_us = (dec.backend == gpu_backend && gpu_p95_known) ? gpu_total_p95 : 0.0;
            dec.meets_budget = false;
            dec.reason = "calibrated cpu_backend mismatch (run opensmx_calibrate for builtin_cpu_1t or use dispatch_custom)";
            return dec;
        }
    }

    // 6. Uncalibrated or cross-machine mismatched fallback
    bool use_gpu = (batch_size >= threshold);
    if ((op == OpKind::Sm3Hash || op == OpKind::Sm3Hmac) && total_payload_bytes >= 512u * 1024u && batch_size >= 64u) {
        use_gpu = true;
    }
    dec.backend = use_gpu ? gpu_backend : BackendType::Cpu;
    // Never claim a p95 budget is satisfied without matching calibrated P95 measurements!
    dec.meets_budget = !budget_active;
    if (budget_active) {
        dec.reason = have_cal
            ? "profile mismatch (device or cpu_backend); cannot verify p95 budget — re-run opensmx_calibrate"
            : "uncalibrated profile; cannot verify p95 budget — run opensmx_calibrate";
    } else {
        dec.reason = use_gpu
            ? "above default uncalibrated threshold (run opensmx_calibrate for per-machine profile)"
            : "below default uncalibrated threshold (run opensmx_calibrate for per-machine profile)";
    }
    return dec;
}

size_t DynamicDispatcher::recommend_max_batch(OpKind op, double max_p95_us, double queue_wait_us,
                                              const std::string& cpu_backend) const {
    if (max_p95_us <= 0.0) return 0;
    const OpCalibration* cal = profile_.find(op, cpu_backend);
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
