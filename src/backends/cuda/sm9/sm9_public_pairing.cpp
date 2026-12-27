// Single public pairing for the CUDA API. This is the same Optimal R-ate
// pairing and tower representation as sm9_curve.cuh. Only the two master
// public key combinations are exposed. This code is NOT constant time.
#include "sm9_public_pairing.h"
#include <cstring>

#if defined(__x86_64__) && defined(__SIZEOF_INT128__) && !defined(_MSC_VER)
#include <immintrin.h>
#if defined(__linux__)
#include "core/cuda_transfer_team.h"
#endif

namespace guomi::sm9::detail {
namespace {

using Wide = unsigned __int128;
struct F { uint64_t limb[4]; };
struct F2 { F a, b; };             // u^2 = -2
struct F6 { F2 a, b, c; };         // v^3 = u
struct F12 { F6 a, b; };           // w^2 = v
struct Point { F2 x, y; };
struct Homogeneous { F2 x, y, z; };

// Same modulus, Montgomery radix 2^256, generators and Frobenius factors
// as DC_Q, DC_P* and DC_*FROB* in sm9_fp.cuh and sm9_curve.cuh.
constexpr uint64_t mont_factor = 0x892bc42c2f2ee42bULL; // -1/q mod 2^64
constexpr F modulus = {{0xe56f9b27e351457dULL, 0x21f2934b1a7aeedbULL, 0xd603ab4ff58ec745ULL, 0xb640000002a3a6f1ULL}};
constexpr F one = {{0x1a9064d81caeba83ULL, 0xde0d6cb4e5851124ULL, 0x29fc54b00a7138baULL, 0x49bffffffd5c590eULL}};
constexpr F p1x = {{0x22e935e29860501bULL, 0xa946fd5e0073282cULL, 0xefd0cec817a649beULL, 0x5129787c869140b5ULL}};
constexpr F p1y = {{0xee779649eb87f7c7ULL, 0x15563cbdec30a576ULL, 0x326353912824efbfULL, 0x7215717763c39828ULL}};
constexpr F p2x0 = {{0x260226a68ce2da8fULL, 0x7ee5645edbf6c06bULL, 0xf8f57c82b1495444ULL, 0x61fcf018bc47c4d1ULL}};
constexpr F p2x1 = {{0xdb6db4822750a8a6ULL, 0x84c6135a5121f134ULL, 0x1874032f88791d41ULL, 0x905112f2b85f3a37ULL}};
constexpr F p2y0 = {{0xc03f138f9171c24aULL, 0x92fbab45a15a3ca7ULL, 0x2445561e2ff77cdbULL, 0x108495e0c0f62eceULL}};
constexpr F p2y1 = {{0xf7b82dac4c89bfbbULL, 0x3706f3f6a49dc12fULL, 0x1e29de93d3eef769ULL, 0x81e448c3c76a5d53ULL}};
constexpr F w1 = {{0x1a98dfbd4575299fULL, 0x9ec8547b245c54fdULL, 0xf51f5eac13df846cULL, 0x9ef74015d5a16393ULL}};
constexpr F v1 = {{0xb626197dce4736caULL, 0x08296b3557ed0186ULL, 0x9c705db2fd91512aULL, 0x1c753e748601c992ULL}};
constexpr F w3 = {{0x39b4ef0f3ee72529ULL, 0xdb043bf508582782ULL, 0xb8554ab054ac91e3ULL, 0x9848eec25498cab5ULL}};
constexpr F v2 = {{0x81054fcd94e9c1c4ULL, 0x4c0e91cb8ce2df3eULL, 0x4877b452e8aedfb4ULL, 0x88f53e748b491776ULL}};
constexpr F w5 = {{0x048baa79dcc34107ULL, 0x5e2e7ac4fe76c161ULL, 0x99399754365bd4bcULL, 0xaf91aeac819b0e13ULL}};
constexpr F iv1 = {{0x646a4b5a4e6783b9ULL, 0xd5e4017f8d980f9dULL, 0x8d8bf6fd0cdfe790ULL, 0x2d4ac18b775a8f7bULL}};
constexpr F iw3 = {{0xabbaac18a46a2054ULL, 0x46ee57561222c759ULL, 0x1dae609fa0e23561ULL, 0x1df7113dae0adc3cULL}};
constexpr F iv1sq = {{0x2f4981aa150a0eb3ULL, 0x19c92815c28ded55ULL, 0x39934d9cf7fd761bULL, 0x99cac18b7ca1dd5fULL}};
static_assert(modulus.limb[0] * mont_factor == UINT64_MAX);

inline F add_raw(const F& x, const F& y, uint64_t& carry) {
    F r;
    unsigned char c = 0;
    for (int i = 0; i < 4; ++i) {
        unsigned long long word;
        c = _addcarry_u64(c, x.limb[i], y.limb[i], &word);
        r.limb[i] = word;
    }
    carry = c;
    return r;
}

inline F sub_raw(const F& x, const F& y, uint64_t& borrow) {
    F r;
    unsigned char b = 0;
    for (int i = 0; i < 4; ++i) {
        unsigned long long word;
        b = _subborrow_u64(b, x.limb[i], y.limb[i], &word);
        r.limb[i] = word;
    }
    borrow = b;
    return r;
}

// Modular correction depends on the public input. Use a single test and
// four baseline x86-64 conditional moves to avoid unpredictable branches.
inline F select_if(F x, const F& y, uint64_t condition) {
#if defined(__GNUC__) || defined(__clang__)
    asm("test %[c], %[c]\n\t"
        "cmovnz{ %[y0], %[x0]| %[x0], %[y0]}\n\t"
        "cmovnz{ %[y1], %[x1]| %[x1], %[y1]}\n\t"
        "cmovnz{ %[y2], %[x2]| %[x2], %[y2]}\n\t"
        "cmovnz{ %[y3], %[x3]| %[x3], %[y3]}"
        : [x0] "+&r"(x.limb[0]), [x1] "+&r"(x.limb[1]),
          [x2] "+&r"(x.limb[2]), [x3] "+&r"(x.limb[3])
        : [c] "r"(condition), [y0] "rm"(y.limb[0]), [y1] "rm"(y.limb[1]),
          [y2] "rm"(y.limb[2]), [y3] "rm"(y.limb[3])
        : "cc");
    return x;
#else
    return condition ? y : x;
#endif
}

inline F reduce(const F& x, uint64_t high) {
    uint64_t borrow;
    const F reduced = sub_raw(x, modulus, borrow);
    return select_if(x, reduced, high | (borrow ^ 1));
}

inline F operator+(const F& x, const F& y) {
    uint64_t high;
    const F sum = add_raw(x, y, high);
    return reduce(sum, high);
}

inline F operator-(const F& x, const F& y) {
    uint64_t borrow, carry;
    const F diff = sub_raw(x, y, borrow);
    return select_if(diff, add_raw(diff, modulus, carry), borrow);
}

inline F half(F x) {
    uint64_t high = 0;
    if (x.limb[0] & 1) x = add_raw(x, modulus, high);
    for (int i = 3; i >= 0; --i) {
        const uint64_t word = x.limb[i];
        x.limb[i] = (word >> 1) | (high << 63);
        high = word;
    }
    return x;
}

// Coarsely integrated operand scanning. Keep the extra carry through
// both additions and the single-limb shift before the final subtraction.
inline F operator*(const F& x, const F& y) {
    F t{};
    uint64_t top = 0;
    for (int i = 0; i < 4; ++i) {
        Wide carry = 0;
        for (int j = 0; j < 4; ++j) {
            carry += Wide(x.limb[j]) * y.limb[i] + t.limb[j];
            t.limb[j] = uint64_t(carry);
            carry >>= 64;
        }
        Wide high = top + carry;
        const uint64_t m = t.limb[0] * mont_factor;
        carry = (Wide(m) * modulus.limb[0] + t.limb[0]) >> 64;
        for (int j = 1; j < 4; ++j) {
            carry += Wide(m) * modulus.limb[j] + t.limb[j];
            t.limb[j - 1] = uint64_t(carry);
            carry >>= 64;
        }
        high += carry;
        t.limb[3] = uint64_t(high);
        top = uint64_t(high >> 64);
    }
    return reduce(t, top);
}

inline F2 operator+(const F2& x, const F2& y) { return {x.a + y.a, x.b + y.b}; }
inline F2 operator-(const F2& x, const F2& y) { return {x.a - y.a, x.b - y.b}; }
inline F2 operator*(const F2& x, const F& y) { return {x.a * y, x.b * y}; }
inline F2 operator*(const F2& x, const F2& y) {
    const F a = x.a * y.a, b = x.b * y.b;
    return {a - (b + b), (x.a + x.b) * (y.a + y.b) - a - b};
}
inline F2 square(const F2& x) {
    const F ab = x.a * x.b;
    return {(x.a + x.b) * (x.a - x.b - x.b) + ab, ab + ab};
}
inline F2 times_u(const F2& x) { return {F{} - (x.b + x.b), x.a}; }
inline F2 half(const F2& x) { return {half(x.a), half(x.b)}; }
inline F2 conj(const F2& x) { return {x.a, F{} - x.b}; }
inline F6 times_v(const F6& x) { return {times_u(x.c), x.a, x.b}; }
inline F6 operator+(const F6& x, const F6& y) { return {x.a + y.a, x.b + y.b, x.c + y.c}; }
inline F6 operator-(const F6& x, const F6& y) { return {x.a - y.a, x.b - y.b, x.c - y.c}; }
F6 operator*(const F6& x, const F6& y) {
    const F2 a = x.a * y.a, b = x.b * y.b, c = x.c * y.c;
    return {a + times_u((x.b + x.c) * (y.b + y.c) - b - c),
            (x.a + x.b) * (y.a + y.b) - a - b + times_u(c),
            (x.a + x.c) * (y.a + y.c) - a - c + b};
}
F12 operator*(const F12& x, const F12& y) {
    const F6 a = x.a * y.a, b = x.b * y.b;
    return {a + times_v(b), (x.a + x.b) * (y.a + y.b) - a - b};
}
// Miller lines have only the 00, 01 and 11 coefficients, as in fp12_mul_sparse.
F6 mul01(const F6& x, const F2& y0, const F2& y1) {
    const F2 a = x.a * y0, b = x.b * y1;
    return {a + times_u(x.c * y1), (x.a + x.b) * (y0 + y1) - a - b, x.c * y0 + b};
}
F12 mul_line(const F12& x, const F12& line) {
    const F2& y = line.b.b;
    const F6 a = mul01(x.a, line.a.a, line.a.b);
    const F6 b{times_u(x.b.c * y), x.b.a * y, x.b.b * y};
    return {a + times_v(b), mul01(x.a + x.b, line.a.a, line.a.b + y) - a - b};
}
F12 square(const F12& x) {
    const F6 ab = x.a * x.b;
    return {(x.a + x.b) * (x.a + times_v(x.b)) - ab - times_v(ab), ab + ab};
}

// Same three Fp4 squares as fp12_sqr_cyc. This is valid only after
// the easy part of the final exponentiation has put x in the subgroup.
F12 cyclotomic_square(const F12& x) {
    struct F4 { F2 a, b; };
    auto sq4 = [](const F2& a, const F2& b) -> F4 {
        const F2 aa = square(a), bb = square(b);
        return {aa + times_u(bb), square(a + b) - aa - bb};
    };
    const F4 p = sq4(x.a.a, x.b.b), q = sq4(x.b.a, x.a.c), r = sq4(x.a.b, x.b.c);
    auto sub = [](const F2& a, const F2& b) { const F2 t = a - b; return a + t + t; };
    auto add = [](const F2& a, const F2& b) { const F2 t = a + b; return a + t + t; };
    return {{sub(p.a, x.a.a), sub(q.a, x.a.b), sub(r.a, x.a.c)},
            {add(times_u(r.b), x.b.a), add(p.b, x.b.b), add(q.b, x.b.c)}};
}

F inverse(const F& x) {
    // Fermat inversion for the public intermediate in the final exponent.
    F exponent = modulus;
    exponent.limb[0] -= 2;
    // Four bits at a time, with a fixed public exponent.
    F table[16] = {one, x};
    for (int i = 2; i < 16; ++i) table[i] = table[i-1] * x;
    F r = table[exponent.limb[3] >> 60];
    for (int bit = 248; bit >= 0; bit -= 4) {
        for (int k = 0; k < 4; ++k) r = r * r;
        const unsigned digit = (exponent.limb[bit / 64] >> (bit % 64)) & 15u;
        if (digit) r = r * table[digit];
    }
    return r;
}
F2 inverse(const F2& x) {
    const F b = x.b * x.b;
    return conj(x) * inverse(x.a * x.a + b + b);
}
F6 inverse(const F6& x) {
    const F2 a = x.a * x.a - times_u(x.b * x.c);
    const F2 b = times_u(x.c * x.c) - x.a * x.b;
    const F2 c = x.b * x.b - x.a * x.c;
    const F2 factor = inverse(x.a * a + times_u(x.c * b + x.b * c));
    return {a * factor, b * factor, c * factor};
}
F12 inverse(const F12& x) {
    const F6 factor = inverse(x.a * x.a - times_v(x.b * x.b));
    return {x.a * factor, (F6{} - x.b) * factor};
}
F12 conj(const F12& x) { return {x.a, F6{} - x.b}; }
F12 frob(const F12& x) {
    return {{conj(x.a.a), conj(x.a.b) * v1, conj(x.a.c) * v2},
            {conj(x.b.a) * w1, conj(x.b.b) * w3, conj(x.b.c) * w5}};
}

F12 double_line(Homogeneous& t, const F& x3, const F& neg_y) {
    const F2 a = half(t.x * t.y), b = square(t.y), c = square(t.z);
    const F2 u = times_u(c), u3 = u + u + u, u6 = u3 + u3;
    const F2 e = u6 + u6 + u3, f = e + e + e;
    const F2 g = half(b + f), h = square(t.y + t.z) - b - c;
    const F2 e2 = square(e);
    const F12 line = {{e - b, square(t.x) * x3, {}}, {{}, h * neg_y, {}}};
    t = {a * (b - f), square(g) - (e2 + e2 + e2), b * h};
    return line;
}

F12 add_line(Homogeneous& t, const Point& q, const F& neg_x, const F& y) {
    const F2 theta = t.y - q.y * t.z, lambda = t.x - q.x * t.z;
    const F2 d = square(lambda), e = lambda * d, g = t.x * d;
    const F2 h = e + t.z * square(theta) - g - g;
    const F12 line = {{theta * q.x - lambda * q.y, theta * neg_x, {}}, {{}, lambda * y, {}}};
    t = {lambda * h, theta * (g - h) - t.y * e, t.z * e};
    return line;
}

F12 power_t(const F12& x) {
    // t = 3*2^61 + 3*2^21 - 7*2^16 - 3*2^9 - 7*2^4 - 3*2.
    // Conjugation is inversion in the cyclotomic subgroup.
    const F12 x3 = cyclotomic_square(x) * x;
    const F12 inv7 = conj(cyclotomic_square(x3) * x), inv3 = conj(x3);
    F12 r = x3;
    for (int i = 60; i >= 0; --i) {
        r = cyclotomic_square(r);
        if (i == 21) r = r * x3;
        else if (i == 16 || i == 4) r = r * inv7;
        else if (i == 9 || i == 1) r = r * inv3;
    }
    return r;
}

// Same addition chain as the device final exponentiation.
F12 final_exponent(const F12& input) {
    const F12 easy = conj(input) * inverse(input);
    const F12 f = frob(frob(easy)) * easy;
    const F12 ft = power_t(f), ft2 = power_t(ft), ft3 = power_t(ft2);
    const F12 y6 = conj(ft3 * frob(ft3));
    const F12 y4 = conj(ft * frob(ft2)), y5 = conj(ft2);
    const F12 base = cyclotomic_square(y6) * y4 * y5;
    const F12 t1 = base * y5 * conj(frob(ft));
    const F12 t2 = cyclotomic_square(t1) * base * frob(frob(ft2));
    const F12 t3 = cyclotomic_square(t2), last = t3 * conj(f);
    const F12 fq = frob(f), fq2 = frob(fq);
    return cyclotomic_square(last) * t3 * fq * fq2 * frob(fq2);
}

Fp12 pairing(const F& x, const F& y, const Point& q) {
    const F neg_x = F{} - x, neg_y = F{} - y, x3 = x + x + x;
    const Point neg_q{q.x, F2{} - q.y};
    Homogeneous t{q.x, q.y, {one, {}}};
    F12 f = double_line(t, x3, neg_y);
    // Same signed Miller loop (6t+2) as sm9_pairing_dev.
    for (int bit = 63; bit >= 0; --bit) {
        f = mul_line(square(f), double_line(t, x3, neg_y));
        if (bit == 62 || bit == 25 || bit == 21 || bit == 8 || bit == 6)
            f = mul_line(f, add_line(t, q, neg_x, y));
        else if (bit == 19 || bit == 17 || bit == 13 || bit == 11 || bit == 1)
            f = mul_line(f, add_line(t, neg_q, neg_x, y));
    }
    f = mul_line(f, add_line(t, {conj(q.x) * iv1, conj(q.y) * iw3}, neg_x, y));
    f = mul_line(f, add_line(t, {q.x * iv1sq, q.y}, neg_x, y));
    const F12 result = final_exponent(f);
    // Both layouts contain twelve 256-bit coefficients, little-endian.
    static_assert(sizeof(result) == sizeof(Fp12));
    Fp12 out;
    std::memcpy(&out, &result, sizeof(out));
    return out;
}
// Mirror g2_from_bytes129_checked and g2_is_in_subgroup for public signing
// master keys only. As in the device Jacobian routines, z=0 denotes infinity.
struct Jacobian { F2 x, y, z; };
bool zero(const F2& x) {
    static_assert(sizeof(F2) == 8 * sizeof(uint64_t));
    constexpr F2 empty{};
    return std::memcmp(&x, &empty, sizeof(x)) == 0;
}
Jacobian affine(const Point& p) { return {p.x, p.y, {one, {}}}; }
Jacobian twice(const Jacobian& p) {
    if (zero(p.z) || zero(p.y)) return {};
    const F2 a = square(p.x), b = square(p.y), c = square(b);
    const F2 tmp = square(p.x + b) - a - c, d = tmp + tmp, e = a + a + a;
    const F2 x = square(e) - d - d, yz = p.y * p.z;
    const F2 c2 = c + c, c4 = c2 + c2;
    return {x, e * (d - x) - c4 - c4, yz + yz};
}
Jacobian mixed(const Jacobian& p, const Point& q) {
    if (zero(p.z)) return affine(q);
    const F2 zz = square(p.z), h = q.x * zz - p.x, dy = q.y * (p.z * zz) - p.y;
    if (zero(h)) return zero(dy) ? twice(p) : Jacobian{};
    const F2 r = dy + dy, hh = square(h), i = hh + hh + hh + hh;
    const F2 j = h * i, v = p.x * i, x = square(r) - j - v - v, yj = p.y * j;
    return {x, r * (v - x) - yj - yj, square(p.z + h) - zz - hh};
}
bool in_subgroup(const Point& q) {
    const Point q2{q.x * iv1sq, F2{} - q.y};
    const Point q3{conj(q2.x) * iv1, conj(q2.y) * iw3};
    Jacobian s = mixed(affine(q), q2);
    if (!zero(s.z)) {
        const F2 z = inverse(s.z), zz = square(z);
        const Point a{s.x * zz, s.y * (zz * z)};
        s = affine(a);
        constexpr uint64_t two_t = 0xC000000000B1F314ULL;
        for (int bit = 62; bit >= 0; --bit) {
            s = twice(s);
            if ((two_t >> bit) & 1) s = mixed(s, a);
        }
    }
    return zero(mixed(mixed(s, q), q3).z);
}
bool decode_field(F& out, const uint8_t* bytes) {
    constexpr F r2 = {{0x27dea312b417e2d2ULL, 0x88f8105fae1a5d3fULL,
                       0xe479b522d6706e7bULL, 0x2ea795a656f62fbdULL}};
    F x{};
    for (int i = 0; i < 32; ++i)
        x.limb[3 - i / 8] = (x.limb[3 - i / 8] << 8) | bytes[i];
    uint64_t borrow;
    sub_raw(x, modulus, borrow);
    if (!borrow) return false;
    out = x * r2;
    return true;
}
} // namespace

bool decode_signing_master(G2Affine& master, const uint8_t* bytes) noexcept {
    Point q;
    if (bytes[0] != 4 || !decode_field(q.x.b, bytes + 1) || !decode_field(q.x.a, bytes + 33) ||
        !decode_field(q.y.b, bytes + 65) || !decode_field(q.y.a, bytes + 97)) return false;
    const F2 twist_b{{}, one + one + one + one + one};
    if (!zero(square(q.y) - (square(q.x) * q.x + twist_b)) || !in_subgroup(q)) return false;
    static_assert(sizeof(q) == sizeof(master));
    std::memcpy(&master, &q, sizeof(q));
    return true;
}

static Fp12 compute_public_pairing(const G2Affine& master) noexcept {
    Point q;
    static_assert(sizeof(q) == sizeof(master));
    std::memcpy(&q, &master, sizeof(q));
    return pairing(p1x, p1y, q);
}

static Fp12 compute_public_pairing(const G1Affine& master) noexcept {
    F x, y;
    std::memcpy(&x, &master.x, sizeof(x));
    std::memcpy(&y, &master.y, sizeof(y));
    return pairing(x, y, {{p2x0, p2x1}, {p2y0, p2y1}});
}

// Keep only one validated public pairing per group per host thread.
// The powers are built anew on every call. Never retain device addresses,
// user buffers, nonces, private points, or protocol outputs.
template<class PointType>
static Fp12 last_public_pairing(const PointType& point) noexcept {
    struct Entry {
        PointType key;
        Fp12 value;
        bool valid;
    };
    static thread_local Entry last{};
    if (!last.valid || std::memcmp(&point, &last.key, sizeof(point)) != 0) {
        last.value = compute_public_pairing(point);
        last.key = point;
        last.valid = true;
    }
    return last.value;
}

Fp12 public_pairing(const G2Affine& master) noexcept { return last_public_pairing(master); }
Fp12 public_pairing(const G1Affine& master) noexcept { return last_public_pairing(master); }

#if defined(__linux__)
static int public_worker_count() noexcept {
    cpu_set_t cpus;
    const int count = sched_getaffinity(0, sizeof cpus, &cpus) == 0 ? CPU_COUNT(&cpus) : 1;
    return count > 2 ? 2 : (count == 2 ? 1 : 0);
}

void prepare_public_workers() noexcept {
    cuda_team::Team team;
    if (team.claim(public_worker_count())) team.wake();
}

// The same 13 x 16 public powers as fill_gt_w5_tbl_block. Only the
// powers of two form a dependency chain across rows. Publish those in
// the caller's table so helpers can fill complete rows independently.
static bool parallel_window_table(const Fp12& pairing, Fp12* table) noexcept {
    const int helpers = public_worker_count();
    cuda_team::Team team;
    if (!helpers || !team.claim(helpers)) return false;
    std::atomic<unsigned> ready{0}, next{0};
    auto finish_rows = [&] {
        for (;;) {
            unsigned w = next.load(std::memory_order_relaxed);
            if (w >= ready.load(std::memory_order_acquire)) return;
            if (!next.compare_exchange_weak(w, w + 1, std::memory_order_relaxed)) continue;

            Fp12* dst = table + 16 * w;
            F12 row[15];
            std::memcpy(row, dst, sizeof(F12));
            for (int k = 1; k <= 7; ++k) {
                if (k == 1 || k == 2 || k == 4)
                    std::memcpy(&row[2 * k - 1], dst + (2 * k - 1), sizeof(F12));
                else
                    row[2 * k - 1] = cyclotomic_square(row[k - 1]);
                row[2 * k] = row[2 * k - 1] * row[0];
            }
            std::memcpy(dst, row, sizeof(row)); // power 16 is already in place
        }
    };

    auto process = [](void* arg) noexcept {
        (*static_cast<decltype(finish_rows)*>(arg))();
    };
    F12 x;
    std::memcpy(&x, &pairing, sizeof(x));
    for (unsigned w = 0; w < 13; ++w) {
        for (unsigned k = 1; k <= 16; k *= 2) {
            std::memcpy(table + 16 * w + k - 1, &x, sizeof(x));
            if (k != 16 || w != 12) x = cyclotomic_square(x);
        }
        ready.store(w + 1, std::memory_order_release);
        if (w == 0) team.submit_optional(0, process, &finish_rows);
        if (w == 2 && helpers > 1) team.submit_optional(1, process, &finish_rows);
    }
    finish_rows();
    team.cancel_or_join();
    return true;
}
#else
void prepare_public_workers() noexcept {}
#endif

// Compute the same 13 x 16 public powers as fill_gt_w5_tbl_block.
// Derive the next window from the last power of each row.
void public_window_table(const Fp12& pairing, Fp12* table) noexcept {
#if defined(__linux__)
    if (parallel_window_table(pairing, table)) return;
#endif
    F12 x;
    std::memcpy(&x, &pairing, sizeof(x));
    for (int w = 0; w < 13; ++w) {
        F12 row[16];
        row[0] = x;
        for (int k = 1; k <= 7; ++k) {
            row[2 * k - 1] = cyclotomic_square(row[k - 1]);
            row[2 * k] = row[2 * k - 1] * x;
        }
        row[15] = cyclotomic_square(row[7]);
        std::memcpy(table + 16 * w, row, sizeof(row));
        if (w < 12) x = cyclotomic_square(row[15]);
    }
}

// E(Fq) has cofactor one. Use the same canonical decoding and curve
// equation as g1_from_bytes65_checked before expanding any public key.
bool decode_encryption_master(G1Affine& master, const uint8_t* bytes) noexcept {
    F x, y;
    if (bytes[0] != 4 || !decode_field(x, bytes + 1) || !decode_field(y, bytes + 33)) return false;
    const F lhs = y * y, rhs = x * x * x + one + one + one + one + one;
    if (std::memcmp(&lhs, &rhs, sizeof(F)) != 0) return false;
    static_assert(sizeof(F) == sizeof(master.x));
    std::memcpy(&master.x, &x, sizeof(x));
    std::memcpy(&master.y, &y, sizeof(y));
    return true;
}

// Rows 0..63 start at [16^i]Ppub. Row 64 is the final signed-digit carry.
// Only validated public points reach this variable-time routine. No row can
// be infinity, so one inversion suffices to normalize all 65 Jacobians.
void public_g1_windows(const G1Affine& master, G1Affine* bases) noexcept {
    struct G1Point { F x, y, z; };
    G1Point p;
    std::memcpy(&p.x, &master.x, sizeof(F));
    std::memcpy(&p.y, &master.y, sizeof(F));
    p.z = one;
    G1Point rows[g1_rows];
    F prefix[g1_rows], product = one;
    for (int i = 0; i < g1_rows; ++i) {
        rows[i] = p;
        prefix[i] = product;
        product = product * p.z;
        if (i + 1 == g1_rows) break;
        for (int k = 0; k < 4; ++k) {
            const F a = p.x * p.x, b = p.y * p.y, c = b * b;
            // Use the equivalent Jacobian scaling (X/4, Y/8, Z/2)
            // so that Z' is YZ and a single halving replaces six additions.
            const F d = p.x * b, e = half(a + a + a);
            const F x = e * e - d - d;
            p = {x, e * (d - x) - c, p.y * p.z};
        }
    }
    F inv = inverse(product);
    for (int i = g1_rows - 1; i >= 0; --i) {
        const F zi = inv * prefix[i], zz = zi * zi;
        inv = inv * rows[i].z;
        const F x = rows[i].x * zz, y = rows[i].y * zz * zi;
        std::memcpy(&bases[i].x, &x, sizeof(F));
        std::memcpy(&bases[i].y, &y, sizeof(F));
    }
}

} // namespace guomi::sm9::detail
#endif
