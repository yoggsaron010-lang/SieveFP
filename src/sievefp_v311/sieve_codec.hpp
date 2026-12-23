#pragma once

#include "sieve_bitpack.hpp"
#include "sieve_rans.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <immintrin.h>
#include <limits>
#include <memory>
#include <type_traits>
#include <vector>
#ifdef _OPENMP
#include <omp.h>
#endif

namespace sievefp_v31 {

enum class DecodeStatus : uint8_t {
    Ok = 0,
    InvalidMagic,
    DtypeMismatch,
    InvalidDims,
    OutputTooSmall,
    TruncatedInput,
    CorruptStream,
    InvalidInput
};

struct RangeStats {
    size_t tile_payload_bytes = 0;
    size_t metadata_bytes_touched = 0;
    size_t n_tiles_decoded = 0;
};

struct SieveConfig {
    bool enable_sieve = true;
    bool enable_dec = true;
    bool enable_blind_stride = true;
    bool enable_lorenzo = true;
    bool enable_split_k = true;
    bool enable_rans = true;
    bool enable_avx512 = true;
    bool collect_timing = false;
    bool enable_endian_guard = true;
    bool enable_col_demux = true;
    bool enable_tz_strip = true;
    bool enable_dict = true;
    bool enable_huf4 = true;
    bool enable_bplane = true;
    bool enable_f32_narrow = true;
    bool enable_dict10 = true;
    bool fast_candidate_gates = true;
    size_t min_alt_gain_permille = 5; // >=0.5% (and >=16 B) required to switch to BPLANE/DICT10
};

struct SieveStats {
    size_t n_blocks = 0;
    size_t n_const = 0;
    size_t n_raw = 0;
    size_t n_sieve_dom = 0;
    size_t n_sieve_rep = 0;
    size_t sieved_elems = 0;
    size_t total_elems = 0;
    size_t n_dec = 0;
    size_t n_raw_ou = 0;
    size_t n_d1 = 0;
    size_t n_d2 = 0;
    size_t n_lor2d = 0;
    size_t n_lor3d = 0;
    size_t n_dict = 0;
    size_t n_bplane = 0;
    size_t n_f32_narrow = 0;
    size_t n_dict10 = 0;
    size_t n_bplane_probed = 0;
    size_t n_bplane_tried = 0;
    size_t n_dict10_probed = 0;
    size_t n_dict10_tried = 0;
    size_t n_f32_narrow_probed = 0;
    size_t n_f32_narrow_tried = 0;
    size_t n_tz_blocks = 0;
    uint64_t tz_bits_sum = 0;
    bool bswap_used = false;
    bool col_demux_used = false;
    double avg_tz_bits = 0.0;

    double t_enc_sieve = 0.0;
    double t_enc_pred = 0.0;
    double t_enc_split = 0.0;
    double t_enc_rans = 0.0;

    double t_dec_rans = 0.0;
    double t_dec_unpack = 0.0;
    double t_dec_pred = 0.0;
    double t_dec_sieve = 0.0;
};

namespace detail {

constexpr size_t BLK_SIZE = 8192;
constexpr size_t SUB_SIZE = 256;
constexpr size_t MAX_SUBS = BLK_SIZE / SUB_SIZE; // 32
constexpr uint8_t ESC_SYM = 63;

enum BlkMode : uint8_t {
    BLK_CONST = 0,
    BLK_RAW = 1,
    BLK_ENCODED = 2,
};

enum SieveMode : uint8_t {
    SIEVE_NONE = 0,
    SIEVE_DOM = 1,
    SIEVE_REP = 2,
};

enum PredMode : uint8_t {
    PRED_RAW_OU = 0,
    PRED_D1 = 1,
    PRED_D2 = 2,
    PRED_LOR2D = 3,
    PRED_LOR3D = 4,
    PRED_DEC = 5,
    PRED_DICT = 6,
    PRED_BPLANE = 7,
    PRED_F32_NARROW = 8,
    PRED_DICT10 = 9,
};

inline void store_u64(uint8_t* p, uint64_t v) { std::memcpy(p, &v, 8); }
inline void store_u32(uint8_t* p, uint32_t v) { std::memcpy(p, &v, 4); }
inline void store_u16(uint8_t* p, uint16_t v) { std::memcpy(p, &v, 2); }
inline uint64_t load_u64(const uint8_t* p) { uint64_t v; std::memcpy(&v, p, 8); return v; }
inline uint32_t load_u32(const uint8_t* p) { uint32_t v; std::memcpy(&v, p, 4); return v; }
inline uint16_t load_u16(const uint8_t* p) { uint16_t v; std::memcpy(&v, p, 2); return v; }

template <typename T>
struct Trait;

template <>
struct Trait<float> {
    using UT = uint32_t;
    using ST = int32_t;
    static constexpr int W = 32;
    static constexpr uint8_t dtype_id = 0;
    static constexpr int max_dec_exp = 6;
    static constexpr double max_dec_scaled = 2.0e7;

    static inline UT to_ordered(UT u) {
        UT sign_mask = (UT)((ST)u >> 31);
        return u ^ (sign_mask | 0x80000000u);
    }
    static inline UT from_ordered(UT o) {
        UT sign_mask = ~((UT)((ST)o >> 31));
        return o ^ (sign_mask | 0x80000000u);
    }
    static inline UT zigzag(UT d) {
        ST sd = (ST)d;
        return ((UT)sd << 1) ^ (UT)(sd >> 31);
    }
    static inline UT unzigzag(UT z) {
        return (z >> 1) ^ (UT)(-(ST)(z & 1u));
    }
    static inline int bit_len(UT z) {
        return z == 0 ? 0 : (32 - __builtin_clz(z));
    }
};

template <>
struct Trait<double> {
    using UT = uint64_t;
    using ST = int64_t;
    static constexpr int W = 64;
    static constexpr uint8_t dtype_id = 1;
    static constexpr int max_dec_exp = 10;
    static constexpr double max_dec_scaled = 9.0e15;

    static inline UT to_ordered(UT u) {
        UT sign_mask = (UT)((ST)u >> 63);
        return u ^ (sign_mask | 0x8000000000000000ULL);
    }
    static inline UT from_ordered(UT o) {
        UT sign_mask = ~((UT)((ST)o >> 63));
        return o ^ (sign_mask | 0x8000000000000000ULL);
    }
    static inline UT zigzag(UT d) {
        ST sd = (ST)d;
        return ((UT)sd << 1) ^ (UT)(sd >> 63);
    }
    static inline UT unzigzag(UT z) {
        return (z >> 1) ^ (UT)(-(ST)(z & 1ULL));
    }
    static inline int bit_len(UT z) {
        return z == 0 ? 0 : (64 - __builtin_clzll(z));
    }
};

// Compact decode-only workspace (~389 KB for f64, ~229 KB for f32) fitting inside L2 cache.
// PRED_DICT, PRED_DICT10, and PRED_BPLANE are mutually exclusive per tile, so decode paths
// reuse bp_planes[0] (dict_codes / dict10_lo) and bp_planes[1] (dict10_hi).
template <typename PT>
struct DecodeWorkspace {
    using UT = typename Trait<PT>::UT;
    RansScratch rscratch;
    UT tile[BLK_SIZE];
    UT act[BLK_SIZE];
    UT ou[BLK_SIZE];
    UT z_best[BLK_SIZE];
    uint8_t mask_bytes[BLK_SIZE / 8];
    uint8_t hi_buf[BLK_SIZE];
    uint8_t bp_planes[sizeof(UT)][BLK_SIZE];
    std::conditional_t<sizeof(UT) == 8, std::unique_ptr<DecodeWorkspace<float>>, char> f32_dec_ws{};
};

template <typename PT>
struct CodecWorkspace : DecodeWorkspace<PT> {
    using UT = typename Trait<PT>::UT;
    UT z_cand[BLK_SIZE];
    UT tmp1[BLK_SIZE];
    UT tmp2[BLK_SIZE];
    uint16_t exc_idx[BLK_SIZE];
    UT exc_raw[BLK_SIZE];
    uint8_t mask_comp_buf[BLK_SIZE / 8 + 128];
    uint8_t lo_buf[BLK_SIZE * sizeof(UT) + 1024];
    uint8_t esc_buf[BLK_SIZE * sizeof(UT) + 128];
    uint8_t blk_out[BLK_SIZE * (sizeof(UT) + 2) + 2048];
    UT dict_vals[256];
    uint8_t dict_codes[BLK_SIZE];
    uint8_t dict_out[BLK_SIZE + 256 * sizeof(UT) + 512];
    UT dict_ht_keys[512];
    uint16_t dict_ht_idx[512];
    uint16_t dict_ht_gen[512] = {};
    uint16_t dict_gen = 0;

    // SieveFP-v3 encoder scratch buffers
    uint8_t bp_tmp[BLK_SIZE + 1024];
    uint8_t bp_out[BLK_SIZE * sizeof(UT) + 4096];

    uint32_t f32_vals[BLK_SIZE];
    uint8_t f32_out[BLK_SIZE * 6 + 4096];
    std::conditional_t<sizeof(UT) == 8, std::unique_ptr<CodecWorkspace<float>>, char> f32_ws{};

    UT dict10_vals[1024];
    uint8_t dict10_lo[BLK_SIZE];
    uint8_t dict10_hi[BLK_SIZE];
    uint8_t dict10_out[BLK_SIZE * 2 + 1024 * sizeof(UT) + 1024];
    UT dict10_ht_keys[2048];
    uint16_t dict10_ht_idx[2048];
    uint16_t dict10_ht_gen[2048] = {};
    uint16_t dict10_gen = 0;
    uint16_t dict10_raw_codes[BLK_SIZE];
    uint16_t dict10_freqs[1024];
};

inline const std::array<float, BLK_SIZE + 1>& log2_lut() noexcept {
    static const std::array<float, BLK_SIZE + 1> lut = []() {
        std::array<float, BLK_SIZE + 1> t{};
        t[0] = 0.0f;
        for (size_t i = 1; i <= BLK_SIZE; ++i) t[i] = std::log2(float(i));
        return t;
    }();
    return lut;
}

template <typename UT>
inline UT bswap_elem(UT u) noexcept {
    if constexpr (sizeof(UT) == 4) return __builtin_bswap32(u);
    else return __builtin_bswap64(u);
}

template <typename PT>
inline void bswap_vec(typename Trait<PT>::UT* buf, size_t n) noexcept {
    using UT = typename Trait<PT>::UT;
    size_t i = 0;
    if constexpr (sizeof(UT) == 4) {
        const __m256i shuf = _mm256_set_epi8(
            12, 13, 14, 15, 8, 9, 10, 11, 4, 5, 6, 7, 0, 1, 2, 3,
            12, 13, 14, 15, 8, 9, 10, 11, 4, 5, 6, 7, 0, 1, 2, 3);
        for (; i + 8 <= n; i += 8) {
            __m256i v = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(buf + i));
            v = _mm256_shuffle_epi8(v, shuf);
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(buf + i), v);
        }
    } else {
        const __m256i shuf = _mm256_set_epi8(
            8, 9, 10, 11, 12, 13, 14, 15, 0, 1, 2, 3, 4, 5, 6, 7,
            8, 9, 10, 11, 12, 13, 14, 15, 0, 1, 2, 3, 4, 5, 6, 7);
        for (; i + 4 <= n; i += 4) {
            __m256i v = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(buf + i));
            v = _mm256_shuffle_epi8(v, shuf);
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(buf + i), v);
        }
    }
    for (; i < n; ++i) buf[i] = bswap_elem(buf[i]);
}

template <typename PT>
inline bool detect_big_endian(const typename Trait<PT>::UT* src, size_t n_elems) noexcept {
    using UT = typename Trait<PT>::UT;
    if (n_elems < 128) return false;

    const size_t n_samp = std::min<size_t>(2048, n_elems);
    const size_t step = std::max<size_t>(1, (n_elems - 1) / n_samp);
    uint32_t cnt_b0[256] = {};
    uint32_t cnt_msb[256] = {};
    size_t n_nz = 0;
    size_t bswap_subnormal = 0;
    uint64_t bits_nat = 0;
    uint64_t bits_swp = 0;
    size_t n_pairs = 0;

    constexpr UT exp_mask = (sizeof(UT) == 4) ? UT(0x7F800000u) : UT(0x7FF0000000000000ULL);
    constexpr int msb_shift = (sizeof(UT) == 4) ? 24 : 56;

    for (size_t k = 0; k < n_samp; ++k) {
        size_t idx = k * step;
        if (idx + 1 >= n_elems) break;
        UT u = src[idx];
        UT u1 = src[idx + 1];
        UT su = bswap_elem(u);
        UT su1 = bswap_elem(u1);
        if (u != 0) {
            n_nz++;
            cnt_b0[u & 0xFFu]++;
            cnt_msb[(u >> msb_shift) & 0xFFu]++;
            if ((su & exp_mask) == 0) bswap_subnormal++;
        }
        UT dn = Trait<PT>::zigzag(Trait<PT>::to_ordered(u1) - Trait<PT>::to_ordered(u));
        UT ds = Trait<PT>::zigzag(Trait<PT>::to_ordered(su1) - Trait<PT>::to_ordered(su));
        bits_nat += (uint64_t)Trait<PT>::bit_len(dn);
        bits_swp += (uint64_t)Trait<PT>::bit_len(ds);
        n_pairs++;
    }

    if (n_nz < 64 || n_pairs < 64) return false;
    if (double(bswap_subnormal) > 0.02 * double(n_nz)) return false;

    auto shannon_h = [&](const uint32_t* cnt) -> double {
        double h = 0.0;
        double inv = 1.0 / double(n_nz);
        for (int b = 0; b < 256; ++b) {
            if (cnt[b] > 0) {
                double p = double(cnt[b]) * inv;
                h -= p * std::log2(p);
            }
        }
        return h;
    };
    double h_b0 = shannon_h(cnt_b0);
    double h_msb = shannon_h(cnt_msb);
    if (h_b0 + 1.5 >= h_msb) return false;
    return bits_swp < bits_nat;
}

template <typename PT>
inline int detect_tz_bits(const typename Trait<PT>::UT* in, size_t n) noexcept {
    using UT = typename Trait<PT>::UT;
    __m256i vor = _mm256_setzero_si256();
    size_t i = 0;
    constexpr size_t step = 32 / sizeof(UT);
    for (; i + step <= n; i += step) {
        __m256i v = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(in + i));
        vor = _mm256_or_si256(vor, v);
    }
    alignas(32) UT lanes[step];
    _mm256_store_si256(reinterpret_cast<__m256i*>(lanes), vor);
    UT or_all = 0;
    for (size_t k = 0; k < step; ++k) or_all |= lanes[k];
    for (; i < n; ++i) or_all |= in[i];
    if (or_all == 0) return 0;
    int tz = (sizeof(UT) == 4) ? __builtin_ctz(or_all) : __builtin_ctzll(or_all);
    return std::min<int>(tz, Trait<PT>::W - 2);
}

template <typename PT>
inline void undo_tz_ordered_vec(const typename Trait<PT>::UT* __restrict in,
                                typename Trait<PT>::UT* __restrict out,
                                size_t n, int tz) noexcept {
    using UT = typename Trait<PT>::UT;
    const int w_eff = Trait<PT>::W - tz;
    const UT sign_bit_eff = UT(1) << (w_eff - 1);
    const UT tz_mask = (UT(1) << tz) - 1;
    for (size_t i = 0; i < n; ++i) {
        UT o_eff = in[i];
        UT o_full = (o_eff << tz) | ((o_eff & sign_bit_eff) ? UT(0) : tz_mask);
        out[i] = Trait<PT>::from_ordered(o_full);
    }
}

template <typename PT>
inline bool try_block_dict(const typename Trait<PT>::UT* __restrict in,
                           size_t n,
                           CodecWorkspace<PT>& ws,
                           size_t& out_bytes,
                           bool allow_huf4) noexcept {
    using UT = typename Trait<PT>::UT;
    auto hash_ut = [](UT u) noexcept -> uint32_t {
        uint64_t x = uint64_t(u) * 0x9E3779B97F4A7C15ULL;
        return uint32_t(x >> 55); // 9 bits -> 0..511
    };

    auto reset_ht = [&]() noexcept {
        ws.dict_gen++;
        if (ws.dict_gen == 0) {
            std::memset(ws.dict_ht_gen, 0, sizeof(ws.dict_ht_gen));
            ws.dict_gen = 1;
        }
    };

    // Fast 128-element probe
    reset_ht();
    uint16_t gen = ws.dict_gen;
    size_t n_samp = std::min<size_t>(128, n);
    size_t step = std::max<size_t>(1, n / n_samp);
    int probe_u = 0;
    for (size_t j = 0; j < n_samp; ++j) {
        UT u = in[j * step];
        uint32_t h = hash_ut(u);
        while (ws.dict_ht_gen[h] == gen) {
            if (ws.dict_ht_keys[h] == u) goto found_probe;
            h = (h + 1) & 511u;
        }
        if (probe_u >= 48) return false;
        ws.dict_ht_gen[h] = gen;
        ws.dict_ht_keys[h] = u;
        probe_u++;
    found_probe:;
    }

    // Full block scan (abort if > 256 unique)
    reset_ht();
    gen = ws.dict_gen;
    int n_unique = 0;
    for (size_t i = 0; i < n; ++i) {
        UT u = in[i];
        uint32_t h = hash_ut(u);
        while (ws.dict_ht_gen[h] == gen) {
            if (ws.dict_ht_keys[h] == u) {
                ws.dict_codes[i] = uint8_t(ws.dict_ht_idx[h]);
                goto found_full;
            }
            h = (h + 1) & 511u;
        }
        if (n_unique >= 256) return false;
        ws.dict_ht_gen[h] = gen;
        ws.dict_ht_keys[h] = u;
        ws.dict_ht_idx[h] = uint16_t(n_unique);
        ws.dict_vals[n_unique] = u;
        ws.dict_codes[i] = uint8_t(n_unique);
        n_unique++;
    found_full:;
    }

    if (n_unique <= 0 || n_unique > 256) return false;
    uint8_t* out = ws.dict_out;
    size_t p = 0;
    out[p++] = uint8_t(n_unique - 1);
    std::memcpy(out + p, ws.dict_vals, size_t(n_unique) * sizeof(UT));
    p += size_t(n_unique) * sizeof(UT);
    p += rans_compress_u8(ws.dict_codes, n, out + p, ws.rscratch, n_unique, allow_huf4);
    out_bytes = p;
    return true;
}

template <typename PT>
inline bool try_bplane_encode(const typename Trait<PT>::UT* __restrict in,
                              size_t m,
                              CodecWorkspace<PT>& ws,
                              bool allow_huf4,
                              size_t budget_bytes,
                              bool fast_gate,
                              SieveStats& stats,
                              size_t& out_bytes) noexcept {
    using UT = typename Trait<PT>::UT;
    constexpr size_t NP = sizeof(UT);
    if (m < 16) return false;

    ++stats.n_bplane_probed;
    const auto& l2 = log2_lut();

    // Fast pure-per-tile 512-sample Miller-Madow entropy lower-bound pre-filter
    if (fast_gate && m >= 256) {
        const size_t n_samp = std::min<size_t>(512, m);
        const size_t step = m / n_samp;
        const float inv_n = 1.0f / float(n_samp);
        const float log2_n = l2[n_samp];
        const float mm_scale = 1.0f / (2.0f * float(n_samp) * 0.69314718f);

        uint16_t scnt[NP][256] = {};
        for (size_t j = 0; j < n_samp; ++j) {
            UT v = in[j * step];
            for (size_t p = 0; p < NP; ++p) {
                ++scnt[p][uint8_t(v >> (p * 8))];
            }
        }
        float est_bytes = 1.0f;
        for (size_t p = 0; p < NP; ++p) {
            float sum_c_logc = 0.0f;
            int n_uniq = 0;
            for (int s = 0; s < 256; ++s) {
                uint16_t c = scnt[p][s];
                if (c > 0) {
                    ++n_uniq;
                    sum_c_logc += float(c) * l2[c];
                }
            }
            float h_plug = log2_n - sum_c_logc * inv_n;
            if (h_plug < 0.0f) h_plug = 0.0f;
            float h_mm = h_plug + (n_uniq > 1 ? float(n_uniq - 1) * mm_scale : 0.0f);
            if (h_mm > 8.0f) h_mm = 8.0f;
            if (h_mm < 7.70f) {
                est_bytes += float(m) * h_mm * 0.125f + 32.0f;
            } else {
                est_bytes += float(m);
            }
        }
        if (est_bytes > float(budget_bytes) * 1.03f) {
            return false;
        }
    }

    ++stats.n_bplane_tried;

    for (size_t i = 0; i < m; ++i) {
        UT v = in[i];
        for (size_t p = 0; p < NP; ++p) {
            ws.bp_planes[p][i] = uint8_t(v >> (p * 8));
        }
    }

    const float inv_m = 1.0f / float(m);
    const float log2_m = l2[m];
    float h_plane[NP];
    size_t lb_plane[NP];
    for (size_t p = 0; p < NP; ++p) {
        const uint8_t* plane = ws.bp_planes[p];
        uint16_t cnt[256] = {};
        for (size_t i = 0; i < m; ++i) ++cnt[plane[i]];

        float sum_c_logc = 0.0f;
        for (int s = 0; s < 256; ++s) {
            uint16_t c = cnt[s];
            if (c > 0) sum_c_logc += float(c) * l2[c];
        }
        float h = log2_m - sum_c_logc * inv_m;
        if (h < 0.0f) h = 0.0f;
        h_plane[p] = h;
        lb_plane[p] = (h < 7.80f) ? size_t(float(m) * h * 0.125f) : m;
    }

    size_t rem_lb[NP];
    rem_lb[NP - 1] = 0;
    for (size_t p = NP - 1; p > 0; --p) {
        rem_lb[p - 1] = rem_lb[p] + lb_plane[p];
    }
    if (fast_gate && (1 + lb_plane[0] + rem_lb[0] >= budget_bytes)) {
        return false;
    }

    uint8_t* out = ws.bp_out;
    size_t pos = 1;
    uint8_t plane_mask = 0;

    for (size_t p = 0; p < NP; ++p) {
        const uint8_t* plane = ws.bp_planes[p];
        if (h_plane[p] < 7.80f) {
            size_t clen = rans_compress_u8(plane, m, ws.bp_tmp, ws.rscratch, 256, allow_huf4);
            if (clen + 8 < m) {
                plane_mask |= uint8_t(1u << p);
                std::memcpy(out + pos, ws.bp_tmp, clen);
                pos += clen;
                if (fast_gate && (pos + rem_lb[p] >= budget_bytes)) return false;
                continue;
            }
        }
        std::memcpy(out + pos, plane, m);
        pos += m;
        if (fast_gate && (pos + rem_lb[p] >= budget_bytes)) return false;
    }

    if (plane_mask == 0) return false;
    out[0] = plane_mask;
    out_bytes = pos;
    return true;
}

template <typename PT>
inline DecodeStatus decode_bplane_safe(const uint8_t* __restrict in,
                                       size_t comp_avail,
                                       size_t m,
                                       typename Trait<PT>::UT* __restrict out,
                                       DecodeWorkspace<PT>& ws,
                                       SieveStats& stats,
                                       const SieveConfig& cfg,
                                       size_t& consumed_out) noexcept {
    using UT = typename Trait<PT>::UT;
    using Clock = std::chrono::steady_clock;
    constexpr size_t NP = sizeof(UT);
    consumed_out = 0;
    if (comp_avail < 1) return DecodeStatus::TruncatedInput;
    uint8_t pmask = in[0];
    if ((pmask >> NP) != 0) return DecodeStatus::CorruptStream;
    size_t pos = 1;

    const uint8_t* ptrs[8] = {};
    for (size_t p = 0; p < NP; ++p) {
        if ((pmask >> p) & 1u) {
            auto t0 = cfg.collect_timing ? Clock::now() : Clock::time_point{};
            size_t used = 0;
            if (!rans_decompress_u8_safe(in + pos, comp_avail - pos, m, ws.bp_planes[p], ws.rscratch, used)) {
                return DecodeStatus::CorruptStream;
            }
            pos += used;
            if (cfg.collect_timing) stats.t_dec_rans += std::chrono::duration<double>(Clock::now() - t0).count();
            ptrs[p] = ws.bp_planes[p];
        } else {
            if (comp_avail - pos < m) return DecodeStatus::TruncatedInput;
            ptrs[p] = in + pos;
            pos += m;
        }
    }

    auto t0 = cfg.collect_timing ? Clock::now() : Clock::time_point{};
    if constexpr (NP == 4) {
        const uint8_t* __restrict p0 = ptrs[0];
        const uint8_t* __restrict p1 = ptrs[1];
        const uint8_t* __restrict p2 = ptrs[2];
        const uint8_t* __restrict p3 = ptrs[3];
        size_t i = 0;
        for (; i + 16 <= m; i += 16) {
            __m128i b0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(p0 + i));
            __m128i b1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(p1 + i));
            __m128i b2 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(p2 + i));
            __m128i b3 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(p3 + i));
            __m128i lo01 = _mm_unpacklo_epi8(b0, b1);
            __m128i hi01 = _mm_unpackhi_epi8(b0, b1);
            __m128i lo23 = _mm_unpacklo_epi8(b2, b3);
            __m128i hi23 = _mm_unpackhi_epi8(b2, b3);
            _mm_storeu_si128(reinterpret_cast<__m128i*>(out + i + 0),  _mm_unpacklo_epi16(lo01, lo23));
            _mm_storeu_si128(reinterpret_cast<__m128i*>(out + i + 4),  _mm_unpackhi_epi16(lo01, lo23));
            _mm_storeu_si128(reinterpret_cast<__m128i*>(out + i + 8),  _mm_unpacklo_epi16(hi01, hi23));
            _mm_storeu_si128(reinterpret_cast<__m128i*>(out + i + 12), _mm_unpackhi_epi16(hi01, hi23));
        }
        for (; i < m; ++i) {
            out[i] = uint32_t(p0[i]) | (uint32_t(p1[i]) << 8) | (uint32_t(p2[i]) << 16) | (uint32_t(p3[i]) << 24);
        }
    } else {
        const uint8_t* __restrict p0 = ptrs[0];
        const uint8_t* __restrict p1 = ptrs[1];
        const uint8_t* __restrict p2 = ptrs[2];
        const uint8_t* __restrict p3 = ptrs[3];
        const uint8_t* __restrict p4 = ptrs[4];
        const uint8_t* __restrict p5 = ptrs[5];
        const uint8_t* __restrict p6 = ptrs[6];
        const uint8_t* __restrict p7 = ptrs[7];
        size_t i = 0;
        for (; i + 16 <= m; i += 16) {
            __m128i b0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(p0 + i));
            __m128i b1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(p1 + i));
            __m128i b2 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(p2 + i));
            __m128i b3 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(p3 + i));
            __m128i b4 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(p4 + i));
            __m128i b5 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(p5 + i));
            __m128i b6 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(p6 + i));
            __m128i b7 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(p7 + i));

            __m128i lo01 = _mm_unpacklo_epi8(b0, b1);
            __m128i hi01 = _mm_unpackhi_epi8(b0, b1);
            __m128i lo23 = _mm_unpacklo_epi8(b2, b3);
            __m128i hi23 = _mm_unpackhi_epi8(b2, b3);
            __m128i lo45 = _mm_unpacklo_epi8(b4, b5);
            __m128i hi45 = _mm_unpackhi_epi8(b4, b5);
            __m128i lo67 = _mm_unpacklo_epi8(b6, b7);
            __m128i hi67 = _mm_unpackhi_epi8(b6, b7);

            __m128i q0_lo = _mm_unpacklo_epi16(lo01, lo23);
            __m128i q0_hi = _mm_unpacklo_epi16(lo45, lo67);
            __m128i q1_lo = _mm_unpackhi_epi16(lo01, lo23);
            __m128i q1_hi = _mm_unpackhi_epi16(lo45, lo67);
            __m128i q2_lo = _mm_unpacklo_epi16(hi01, hi23);
            __m128i q2_hi = _mm_unpacklo_epi16(hi45, hi67);
            __m128i q3_lo = _mm_unpackhi_epi16(hi01, hi23);
            __m128i q3_hi = _mm_unpackhi_epi16(hi45, hi67);

            _mm_storeu_si128(reinterpret_cast<__m128i*>(out + i + 0),  _mm_unpacklo_epi32(q0_lo, q0_hi));
            _mm_storeu_si128(reinterpret_cast<__m128i*>(out + i + 2),  _mm_unpackhi_epi32(q0_lo, q0_hi));
            _mm_storeu_si128(reinterpret_cast<__m128i*>(out + i + 4),  _mm_unpacklo_epi32(q1_lo, q1_hi));
            _mm_storeu_si128(reinterpret_cast<__m128i*>(out + i + 6),  _mm_unpackhi_epi32(q1_lo, q1_hi));
            _mm_storeu_si128(reinterpret_cast<__m128i*>(out + i + 8),  _mm_unpacklo_epi32(q2_lo, q2_hi));
            _mm_storeu_si128(reinterpret_cast<__m128i*>(out + i + 10), _mm_unpackhi_epi32(q2_lo, q2_hi));
            _mm_storeu_si128(reinterpret_cast<__m128i*>(out + i + 12), _mm_unpacklo_epi32(q3_lo, q3_hi));
            _mm_storeu_si128(reinterpret_cast<__m128i*>(out + i + 14), _mm_unpackhi_epi32(q3_lo, q3_hi));
        }
        for (; i < m; ++i) {
            out[i] = uint64_t(p0[i]) | (uint64_t(p1[i]) << 8) | (uint64_t(p2[i]) << 16) | (uint64_t(p3[i]) << 24)
                   | (uint64_t(p4[i]) << 32) | (uint64_t(p5[i]) << 40) | (uint64_t(p6[i]) << 48) | (uint64_t(p7[i]) << 56);
        }
    }
    if (cfg.collect_timing) stats.t_dec_pred += std::chrono::duration<double>(Clock::now() - t0).count();
    consumed_out = pos;
    return DecodeStatus::Ok;
}

template <typename PT>
inline bool try_block_dict10(const typename Trait<PT>::UT* __restrict in,
                             size_t n,
                             CodecWorkspace<PT>& ws,
                             size_t& out_bytes,
                             bool allow_huf4,
                             size_t budget_bytes,
                             bool fast_gate,
                             SieveStats& stats) noexcept {
    using UT = typename Trait<PT>::UT;
    ++stats.n_dict10_probed;
    const auto& l2 = log2_lut();

    auto hash_ut = [](UT u) noexcept -> uint32_t {
        uint64_t x = uint64_t(u) * 0x9E3779B97F4A7C15ULL;
        return uint32_t(x >> 53); // 11 bits -> 0..2047
    };
    auto reset_ht = [&]() noexcept {
        ws.dict10_gen++;
        if (ws.dict10_gen == 0) {
            std::memset(ws.dict10_ht_gen, 0, sizeof(ws.dict10_ht_gen));
            ws.dict10_gen = 1;
        }
    };

    // Fast 256-element probe (cardinality + budget + sample entropy bound)
    reset_ht();
    uint16_t gen = ws.dict10_gen;
    size_t n_samp = std::min<size_t>(256, n);
    size_t step = std::max<size_t>(1, n / n_samp);
    int probe_u = 0;
    uint16_t probe_freqs[232];
    for (size_t j = 0; j < n_samp; ++j) {
        UT u = in[j * step];
        uint32_t h = hash_ut(u);
        while (ws.dict10_ht_gen[h] == gen) {
            if (ws.dict10_ht_keys[h] == u) {
                probe_freqs[ws.dict10_ht_idx[h]]++;
                goto found_probe10;
            }
            h = (h + 1) & 2047u;
        }
        if (probe_u >= 232) return false;
        if (fast_gate && (2 + size_t(probe_u + 1) * sizeof(UT) >= budget_bytes)) return false;
        ws.dict10_ht_gen[h] = gen;
        ws.dict10_ht_keys[h] = u;
        ws.dict10_ht_idx[h] = uint16_t(probe_u);
        probe_freqs[probe_u] = 1;
        probe_u++;
    found_probe10:;
    }

    if (fast_gate) {
        float sum_c_logc = 0.0f;
        for (int k = 0; k < probe_u; ++k) {
            uint16_t c = probe_freqs[k];
            sum_c_logc += float(c) * l2[c];
        }
        float h_probe = l2[n_samp] - sum_c_logc / float(n_samp);
        if (h_probe < 0.0f) h_probe = 0.0f;
        float est_d10 = 2.0f + float(probe_u) * float(sizeof(UT)) + float(n) * h_probe * 0.125f;
        if (est_d10 > float(budget_bytes) * 1.08f) return false;
    }

    // Full block scan (abort if > 1024 unique or table alone exceeds budget)
    reset_ht();
    gen = ws.dict10_gen;
    int n_unique = 0;
    std::memset(ws.dict10_freqs, 0, sizeof(ws.dict10_freqs));
    for (size_t i = 0; i < n; ++i) {
        UT u = in[i];
        uint32_t h = hash_ut(u);
        while (ws.dict10_ht_gen[h] == gen) {
            if (ws.dict10_ht_keys[h] == u) {
                uint16_t id = ws.dict10_ht_idx[h];
                ws.dict10_raw_codes[i] = id;
                ws.dict10_freqs[id]++;
                goto found_full10;
            }
            h = (h + 1) & 2047u;
        }
        if (n_unique >= 1024) return false;
        if (fast_gate && (2 + size_t(n_unique + 1) * sizeof(UT) >= budget_bytes)) return false;
        ws.dict10_ht_gen[h] = gen;
        ws.dict10_ht_keys[h] = u;
        ws.dict10_ht_idx[h] = uint16_t(n_unique);
        ws.dict10_vals[n_unique] = u;
        ws.dict10_raw_codes[i] = uint16_t(n_unique);
        ws.dict10_freqs[n_unique] = 1;
        n_unique++;
    found_full10:;
    }

    if (n_unique <= 0 || n_unique > 1024) return false;

    // Exact information-theoretic lower bound: H(lo8) + H(hi2) >= H(code)
    if (fast_gate) {
        float sum_c_logc = 0.0f;
        for (int k = 0; k < n_unique; ++k) {
            uint16_t c = ws.dict10_freqs[k];
            sum_c_logc += float(c) * l2[c];
        }
        float h_exact = l2[n] - sum_c_logc / float(n);
        if (h_exact < 0.0f) h_exact = 0.0f;
        float lb_bytes = 2.0f + float(n_unique) * float(sizeof(UT)) + float(n) * h_exact * 0.125f + 16.0f;
        if (lb_bytes >= float(budget_bytes)) return false;
    }

    ++stats.n_dict10_tried;

    // Sort dictionary by descending frequency with deterministic index tie-break
    uint16_t order[1024];
    for (int k = 0; k < n_unique; ++k) order[k] = uint16_t(k);
    std::sort(order, order + n_unique, [&](uint16_t a, uint16_t b) {
        return (ws.dict10_freqs[a] != ws.dict10_freqs[b])
             ? (ws.dict10_freqs[a] > ws.dict10_freqs[b])
             : (a < b);
    });
    uint16_t remap[1024];
    UT sorted_vals[1024];
    for (int new_id = 0; new_id < n_unique; ++new_id) {
        remap[order[new_id]] = uint16_t(new_id);
        sorted_vals[new_id] = ws.dict10_vals[order[new_id]];
    }
    for (size_t i = 0; i < n; ++i) {
        uint16_t c = remap[ws.dict10_raw_codes[i]];
        ws.dict10_lo[i] = uint8_t(c & 0xFFu);
        ws.dict10_hi[i] = uint8_t((c >> 8) & 3u);
    }

    uint8_t* out = ws.dict10_out;
    size_t p = 0;
    store_u16(out + p, uint16_t(n_unique - 1)); p += 2;
    std::memcpy(out + p, sorted_vals, size_t(n_unique) * sizeof(UT));
    p += size_t(n_unique) * sizeof(UT);
    p += rans_compress_u8(ws.dict10_lo, n, out + p, ws.rscratch, std::min(n_unique, 256), allow_huf4);
    int hi_alpha = std::max(2, ((n_unique - 1) >> 8) + 1);
    p += rans_compress_u8(ws.dict10_hi, n, out + p, ws.rscratch, hi_alpha, allow_huf4);
    out_bytes = p;
    return true;
}

template <typename PT>
inline DecodeStatus decode_dict10_safe(const uint8_t* __restrict in,
                                       size_t comp_avail,
                                       size_t m_act,
                                       typename Trait<PT>::UT* __restrict pred_out,
                                       DecodeWorkspace<PT>& ws,
                                       SieveStats& stats,
                                       const SieveConfig& cfg,
                                       size_t& consumed_out) noexcept {
    using UT = typename Trait<PT>::UT;
    using Clock = std::chrono::steady_clock;
    consumed_out = 0;
    if (comp_avail < 2) return DecodeStatus::TruncatedInput;
    int n_unique = int(load_u16(in)) + 1;
    if (n_unique < 1 || n_unique > 1024) return DecodeStatus::CorruptStream;
    size_t pos = 2;
    size_t tab_bytes = size_t(n_unique) * sizeof(UT);
    if (comp_avail - pos < tab_bytes) return DecodeStatus::TruncatedInput;
    UT dvals[1024];
    std::memcpy(dvals, in + pos, tab_bytes);
    pos += tab_bytes;

    uint8_t* lo_buf = ws.bp_planes[0];
    uint8_t* hi_buf = ws.bp_planes[1];
    auto t0_r = cfg.collect_timing ? Clock::now() : Clock::time_point{};
    size_t used_lo = 0, used_hi = 0;
    if (!rans_decompress_u8_safe(in + pos, comp_avail - pos, m_act, lo_buf, ws.rscratch, used_lo)) {
        return DecodeStatus::CorruptStream;
    }
    pos += used_lo;
    if (!rans_decompress_u8_safe(in + pos, comp_avail - pos, m_act, hi_buf, ws.rscratch, used_hi)) {
        return DecodeStatus::CorruptStream;
    }
    pos += used_hi;
    if (cfg.collect_timing) stats.t_dec_rans += std::chrono::duration<double>(Clock::now() - t0_r).count();

    auto t0_p = cfg.collect_timing ? Clock::now() : Clock::time_point{};
    for (size_t i = 0; i < m_act; ++i) {
        uint8_t hi = hi_buf[i];
        if (hi > 3u) return DecodeStatus::CorruptStream;
        uint16_t code = uint16_t(lo_buf[i]) | (uint16_t(hi) << 8);
        if (int(code) >= n_unique) return DecodeStatus::CorruptStream;
        pred_out[i] = dvals[code];
    }
    if (cfg.collect_timing) stats.t_dec_pred += std::chrono::duration<double>(Clock::now() - t0_p).count();
    consumed_out = pos;
    return DecodeStatus::Ok;
}

static constexpr double POW10[12] = {
    1.0, 10.0, 100.0, 1000.0, 10000.0, 100000.0,
    1000000.0, 10000000.0, 100000000.0, 1000000000.0, 10000000000.0, 100000000000.0
};

template <typename PT>
inline void to_ordered_vec(const typename Trait<PT>::UT* __restrict in,
                           typename Trait<PT>::UT* __restrict out,
                           size_t n) {
    using UT = typename Trait<PT>::UT;
    size_t i = 0;
    if constexpr (sizeof(UT) == 4) {
        const __m256i msb = _mm256_set1_epi32((int)0x80000000u);
        for (; i + 8 <= n; i += 8) {
            __m256i v = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(in + i));
            __m256i sm = _mm256_srai_epi32(v, 31);
            __m256i res = _mm256_xor_si256(v, _mm256_or_si256(sm, msb));
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(out + i), res);
        }
    } else {
        const __m256i msb = _mm256_set1_epi64x((long long)0x8000000000000000ULL);
        const __m256i zero = _mm256_setzero_si256();
        for (; i + 4 <= n; i += 4) {
            __m256i v = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(in + i));
            __m256i sm = _mm256_cmpgt_epi64(zero, v);
            __m256i res = _mm256_xor_si256(v, _mm256_or_si256(sm, msb));
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(out + i), res);
        }
    }
    for (; i < n; ++i) out[i] = Trait<PT>::to_ordered(in[i]);
}

template <typename PT>
inline void from_ordered_vec(const typename Trait<PT>::UT* __restrict in,
                             typename Trait<PT>::UT* __restrict out,
                             size_t n) {
    using UT = typename Trait<PT>::UT;
    size_t i = 0;
    if constexpr (sizeof(UT) == 4) {
        const __m256i msb = _mm256_set1_epi32((int)0x80000000u);
        const __m256i ones = _mm256_set1_epi32(-1);
        for (; i + 8 <= n; i += 8) {
            __m256i v = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(in + i));
            __m256i sm = _mm256_xor_si256(_mm256_srai_epi32(v, 31), ones);
            __m256i res = _mm256_xor_si256(v, _mm256_or_si256(sm, msb));
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(out + i), res);
        }
    } else {
        const __m256i msb = _mm256_set1_epi64x((long long)0x8000000000000000ULL);
        const __m256i ones = _mm256_set1_epi64x(-1LL);
        const __m256i zero = _mm256_setzero_si256();
        for (; i + 4 <= n; i += 4) {
            __m256i v = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(in + i));
            __m256i sm = _mm256_xor_si256(_mm256_cmpgt_epi64(zero, v), ones);
            __m256i res = _mm256_xor_si256(v, _mm256_or_si256(sm, msb));
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(out + i), res);
        }
    }
    for (; i < n; ++i) out[i] = Trait<PT>::from_ordered(in[i]);
}

inline void prefix_sum_s1_u32(uint32_t* a, size_t n) {
    if (n <= 1) return;
    __m256i carry = _mm256_setzero_si256();
    size_t i = 0;
    for (; i + 8 <= n; i += 8) {
        __m256i x = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(a + i));
        x = _mm256_add_epi32(x, _mm256_slli_si256(x, 4));
        x = _mm256_add_epi32(x, _mm256_slli_si256(x, 8));
        __m256i lo3 = _mm256_permute4x64_epi64(x, 0x55);
        __m256i lo3_bcast = _mm256_shuffle_epi32(lo3, 0xFF);
        __m256i hi_only = _mm256_blend_epi32(_mm256_setzero_si256(), lo3_bcast, 0xF0);
        x = _mm256_add_epi32(x, hi_only);
        x = _mm256_add_epi32(x, carry);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(a + i), x);
        __m256i hi64 = _mm256_permute4x64_epi64(x, 0xFF);
        carry = _mm256_shuffle_epi32(hi64, 0xFF);
    }
    uint32_t acc = (i > 0) ? a[i - 1] : 0;
    for (; i < n; ++i) {
        acc += a[i];
        a[i] = acc;
    }
}

inline void prefix_sum_s1_u64(uint64_t* a, size_t n) {
    if (n <= 1) return;
    __m256i carry = _mm256_setzero_si256();
    size_t i = 0;
    for (; i + 4 <= n; i += 4) {
        __m256i x = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(a + i));
        x = _mm256_add_epi64(x, _mm256_slli_si256(x, 8));
        __m256i x1 = _mm256_permute4x64_epi64(x, 0x55);
        __m256i hi_only = _mm256_blend_epi32(_mm256_setzero_si256(), x1, 0xF0);
        x = _mm256_add_epi64(x, hi_only);
        x = _mm256_add_epi64(x, carry);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(a + i), x);
        carry = _mm256_permute4x64_epi64(x, 0xFF);
    }
    uint64_t acc = (i > 0) ? a[i - 1] : 0;
    for (; i < n; ++i) {
        acc += a[i];
        a[i] = acc;
    }
}

template <typename PT>
inline void unzigzag_vec(const typename Trait<PT>::UT* __restrict in,
                         typename Trait<PT>::UT* __restrict out,
                         size_t n) {
    using UT = typename Trait<PT>::UT;
    size_t i = 0;
    if constexpr (sizeof(UT) == 4) {
        const __m256i one = _mm256_set1_epi32(1);
        const __m256i zero = _mm256_setzero_si256();
        for (; i + 8 <= n; i += 8) {
            __m256i z = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(in + i));
            __m256i neg = _mm256_sub_epi32(zero, _mm256_and_si256(z, one));
            __m256i res = _mm256_xor_si256(_mm256_srli_epi32(z, 1), neg);
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(out + i), res);
        }
    } else {
        const __m256i one = _mm256_set1_epi64x(1);
        const __m256i zero = _mm256_setzero_si256();
        for (; i + 4 <= n; i += 4) {
            __m256i z = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(in + i));
            __m256i neg = _mm256_sub_epi64(zero, _mm256_and_si256(z, one));
            __m256i res = _mm256_xor_si256(_mm256_srli_epi64(z, 1), neg);
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(out + i), res);
        }
    }
    for (; i < n; ++i) out[i] = Trait<PT>::unzigzag(in[i]);
}

template <typename PT>
inline void lorenzo2d_encode(const typename Trait<PT>::UT* __restrict ou,
                             typename Trait<PT>::UT* __restrict z,
                             typename Trait<PT>::UT* __restrict tmp,
                             size_t th, size_t tw) {
    using UT = typename Trait<PT>::UT;
    for (size_t y = 0; y < th; ++y) {
        const UT* r = ou + y * tw;
        UT* tr = tmp + y * tw;
        tr[0] = r[0];
        for (size_t x = 1; x < tw; ++x) tr[x] = r[x] - r[x - 1];
    }
    z[0] = tmp[0];
    for (size_t x = 1; x < tw; ++x) z[x] = Trait<PT>::zigzag(tmp[x]);
    for (size_t y = 1; y < th; ++y) {
        const UT* cur = tmp + y * tw;
        const UT* prv = tmp + (y - 1) * tw;
        UT* zr = z + y * tw;
        for (size_t x = 0; x < tw; ++x) zr[x] = Trait<PT>::zigzag(cur[x] - prv[x]);
    }
}

template <typename PT>
inline void lorenzo2d_decode(const typename Trait<PT>::UT* __restrict z,
                             typename Trait<PT>::UT* __restrict ou,
                             size_t th, size_t tw) {
    using UT = typename Trait<PT>::UT;
    size_t m = th * tw;
    ou[0] = z[0];
    unzigzag_vec<PT>(z + 1, ou + 1, m - 1);
    for (size_t y = 1; y < th; ++y) {
        UT* cur = ou + y * tw;
        const UT* prv = ou + (y - 1) * tw;
        for (size_t x = 0; x < tw; ++x) cur[x] += prv[x];
    }
    for (size_t y = 0; y < th; ++y) {
        if constexpr (sizeof(UT) == 4) prefix_sum_s1_u32(ou + y * tw, tw);
        else prefix_sum_s1_u64(ou + y * tw, tw);
    }
}

template <typename PT>
inline void lorenzo3d_encode(const typename Trait<PT>::UT* __restrict ou,
                             typename Trait<PT>::UT* __restrict z,
                             typename Trait<PT>::UT* __restrict t1,
                             typename Trait<PT>::UT* __restrict t2,
                             size_t td, size_t th, size_t tw) {
    using UT = typename Trait<PT>::UT;
    for (size_t zy = 0; zy < td * th; ++zy) {
        const UT* r = ou + zy * tw;
        UT* d = t1 + zy * tw;
        d[0] = r[0];
        for (size_t x = 1; x < tw; ++x) d[x] = r[x] - r[x - 1];
    }
    for (size_t zz = 0; zz < td; ++zz) {
        UT* dst0 = t2 + zz * th * tw;
        const UT* src0 = t1 + zz * th * tw;
        std::memcpy(dst0, src0, tw * sizeof(UT));
        for (size_t y = 1; y < th; ++y) {
            const UT* cur = src0 + y * tw;
            const UT* prv = src0 + (y - 1) * tw;
            UT* d = dst0 + y * tw;
            for (size_t x = 0; x < tw; ++x) d[x] = cur[x] - prv[x];
        }
    }
    size_t plane = th * tw;
    z[0] = t2[0];
    for (size_t i = 1; i < plane; ++i) z[i] = Trait<PT>::zigzag(t2[i]);
    for (size_t zz = 1; zz < td; ++zz) {
        const UT* cur = t2 + zz * plane;
        const UT* prv = t2 + (zz - 1) * plane;
        UT* dz = z + zz * plane;
        for (size_t i = 0; i < plane; ++i) dz[i] = Trait<PT>::zigzag(cur[i] - prv[i]);
    }
}

template <typename PT>
inline void lorenzo3d_decode(const typename Trait<PT>::UT* __restrict z,
                             typename Trait<PT>::UT* __restrict ou,
                             size_t td, size_t th, size_t tw) {
    using UT = typename Trait<PT>::UT;
    size_t plane = th * tw;
    size_t m = td * plane;
    ou[0] = z[0];
    unzigzag_vec<PT>(z + 1, ou + 1, m - 1);
    for (size_t zz = 1; zz < td; ++zz) {
        UT* cur = ou + zz * plane;
        const UT* prv = ou + (zz - 1) * plane;
        for (size_t i = 0; i < plane; ++i) cur[i] += prv[i];
    }
    for (size_t zz = 0; zz < td; ++zz) {
        UT* base = ou + zz * plane;
        for (size_t y = 1; y < th; ++y) {
            UT* cur = base + y * tw;
            const UT* prv = base + (y - 1) * tw;
            for (size_t x = 0; x < tw; ++x) cur[x] += prv[x];
        }
    }
    for (size_t zy = 0; zy < td * th; ++zy) {
        if constexpr (sizeof(UT) == 4) prefix_sum_s1_u32(ou + zy * tw, tw);
        else prefix_sum_s1_u64(ou + zy * tw, tw);
    }
}

template <typename PT>
inline void d1_encode(const typename Trait<PT>::UT* __restrict ou,
                      typename Trait<PT>::UT* __restrict z,
                      size_t n, size_t s) {
    size_t lim = std::min(n, s);
    for (size_t i = 0; i < lim; ++i) z[i] = ou[i];
    for (size_t i = s; i < n; ++i) z[i] = Trait<PT>::zigzag(ou[i] - ou[i - s]);
}

template <typename PT>
inline void d1_decode(const typename Trait<PT>::UT* __restrict z,
                      typename Trait<PT>::UT* __restrict ou,
                      size_t n, size_t s) {
    using UT = typename Trait<PT>::UT;
    size_t lim = std::min(n, s);
    for (size_t i = 0; i < lim; ++i) ou[i] = z[i];
    if (n <= s) return;
    unzigzag_vec<PT>(z + s, ou + s, n - s);
    if (s == 1) {
        if constexpr (sizeof(UT) == 4) prefix_sum_s1_u32(ou, n);
        else prefix_sum_s1_u64(ou, n);
    } else {
        for (size_t i = s; i < n; ++i) ou[i] += ou[i - s];
    }
}

template <typename PT>
inline void d2_encode(const typename Trait<PT>::UT* __restrict ou,
                      typename Trait<PT>::UT* __restrict z,
                      size_t n, size_t s) {
    using UT = typename Trait<PT>::UT;
    size_t lim1 = std::min(n, s);
    for (size_t i = 0; i < lim1; ++i) z[i] = ou[i];
    size_t lim2 = std::min(n, 2 * s);
    for (size_t i = s; i < lim2; ++i) z[i] = Trait<PT>::zigzag(ou[i] - ou[i - s]);
    for (size_t i = 2 * s; i < n; ++i) {
        UT pred = (UT)(2 * ou[i - s] - ou[i - 2 * s]);
        z[i] = Trait<PT>::zigzag(ou[i] - pred);
    }
}

template <typename PT>
inline void d2_decode(const typename Trait<PT>::UT* __restrict z,
                      typename Trait<PT>::UT* __restrict ou,
                      size_t n, size_t s) {
    using UT = typename Trait<PT>::UT;
    size_t lim1 = std::min(n, s);
    for (size_t i = 0; i < lim1; ++i) ou[i] = z[i];
    if (n <= s) return;
    unzigzag_vec<PT>(z + s, ou + s, n - s);
    size_t lim2 = std::min(n, 2 * s);
    for (size_t i = s; i < lim2; ++i) ou[i] += ou[i - s];
    for (size_t i = 2 * s; i < n; ++i) {
        ou[i] = (UT)(ou[i] + 2 * ou[i - s] - ou[i - 2 * s]);
    }
}

template <typename PT>
inline double score_d1_probe(const typename Trait<PT>::UT* ou, size_t pn, size_t s) {
    if (pn <= s + 4) return 1e9;
    uint64_t sum = 0;
    size_t cnt = pn - s;
    for (size_t i = s; i < pn; ++i) {
        sum += (uint64_t)Trait<PT>::bit_len(Trait<PT>::zigzag(ou[i] - ou[i - s]));
    }
    return (double)sum / (double)cnt;
}

template <typename PT>
inline double score_d2_probe(const typename Trait<PT>::UT* ou, size_t pn, size_t s) {
    using UT = typename Trait<PT>::UT;
    if (pn <= 2 * s + 4) return 1e9;
    uint64_t sum = 0;
    size_t cnt = pn - 2 * s;
    for (size_t i = 2 * s; i < pn; ++i) {
        UT pred = (UT)(2 * ou[i - s] - ou[i - 2 * s]);
        sum += (uint64_t)Trait<PT>::bit_len(Trait<PT>::zigzag(ou[i] - pred));
    }
    return (double)sum / (double)cnt;
}

template <typename PT>
inline double score_residuals(const typename Trait<PT>::UT* z, size_t n, size_t skip = 0) {
    if (n <= skip) return 1e9;
    size_t step = (n - skip > 256) ? ((n - skip) / 256) : 1;
    uint64_t sum = 0;
    size_t cnt = 0;
    for (size_t i = skip; i < n; i += step) {
        sum += (uint64_t)Trait<PT>::bit_len(z[i]);
        ++cnt;
    }
    return (double)sum / (double)cnt;
}

template <typename PT>
inline size_t compact_sieve(const typename Trait<PT>::UT* __restrict tile,
                            size_t m,
                            const uint8_t* __restrict mask_bytes,
                            typename Trait<PT>::UT* __restrict act,
                            bool use_avx512) {
    size_t out_n = 0;
#if defined(__AVX512F__)
    using UT = typename Trait<PT>::UT;
    if (use_avx512) {
        if constexpr (sizeof(UT) == 4) {
            size_t i = 0;
            for (; i + 16 <= m; i += 16) {
                uint16_t km;
                std::memcpy(&km, mask_bytes + (i >> 3), 2);
                __m512i v = _mm512_loadu_si512(reinterpret_cast<const void*>(tile + i));
                _mm512_mask_compressstoreu_epi32(act + out_n, km, v);
                out_n += (size_t)__builtin_popcount((uint32_t)km);
            }
            for (; i < m; ++i) {
                if ((mask_bytes[i >> 3] >> (i & 7)) & 1u) act[out_n++] = tile[i];
            }
            return out_n;
        } else {
            size_t i = 0;
            for (; i + 8 <= m; i += 8) {
                uint8_t km = mask_bytes[i >> 3];
                __m512i v = _mm512_loadu_si512(reinterpret_cast<const void*>(tile + i));
                _mm512_mask_compressstoreu_epi64(act + out_n, km, v);
                out_n += (size_t)__builtin_popcount((uint32_t)km);
            }
            for (; i < m; ++i) {
                if ((mask_bytes[i >> 3] >> (i & 7)) & 1u) act[out_n++] = tile[i];
            }
            return out_n;
        }
    }
#else
    (void)use_avx512;
#endif
    for (size_t i = 0; i < m; ++i) {
        if ((mask_bytes[i >> 3] >> (i & 7)) & 1u) act[out_n++] = tile[i];
    }
    return out_n;
}

template <typename PT>
inline void expand_sieve_dom(const typename Trait<PT>::UT* __restrict act,
                             const uint8_t* __restrict mask_bytes,
                             size_t m,
                             typename Trait<PT>::UT v_dom,
                             typename Trait<PT>::UT* __restrict tile,
                             bool use_avx512) {
    size_t in_i = 0;
#if defined(__AVX512F__)
    using UT = typename Trait<PT>::UT;
    if (use_avx512) {
        if constexpr (sizeof(UT) == 4) {
            const __m512i vfill = _mm512_set1_epi32((int)v_dom);
            size_t i = 0;
            for (; i + 16 <= m; i += 16) {
                uint16_t km;
                std::memcpy(&km, mask_bytes + (i >> 3), 2);
                __m512i v = _mm512_mask_expandloadu_epi32(vfill, km, act + in_i);
                _mm512_storeu_si512(reinterpret_cast<void*>(tile + i), v);
                in_i += (size_t)__builtin_popcount((uint32_t)km);
            }
            for (; i < m; ++i) {
                tile[i] = ((mask_bytes[i >> 3] >> (i & 7)) & 1u) ? act[in_i++] : v_dom;
            }
            return;
        } else {
            const __m512i vfill = _mm512_set1_epi64((long long)v_dom);
            size_t i = 0;
            for (; i + 8 <= m; i += 8) {
                uint8_t km = mask_bytes[i >> 3];
                __m512i v = _mm512_mask_expandloadu_epi64(vfill, km, act + in_i);
                _mm512_storeu_si512(reinterpret_cast<void*>(tile + i), v);
                in_i += (size_t)__builtin_popcount((uint32_t)km);
            }
            for (; i < m; ++i) {
                tile[i] = ((mask_bytes[i >> 3] >> (i & 7)) & 1u) ? act[in_i++] : v_dom;
            }
            return;
        }
    }
#else
    (void)use_avx512;
#endif
    for (size_t i = 0; i < m; ++i) {
        tile[i] = ((mask_bytes[i >> 3] >> (i & 7)) & 1u) ? act[in_i++] : v_dom;
    }
}

template <typename PT>
inline void expand_sieve_rep(const typename Trait<PT>::UT* __restrict act,
                             const uint8_t* __restrict mask_bytes,
                             size_t m,
                             typename Trait<PT>::UT* __restrict tile) {
    using UT = typename Trait<PT>::UT;
    size_t in_i = 0;
    UT prev = 0;
    for (size_t i = 0; i < m; ++i) {
        if ((mask_bytes[i >> 3] >> (i & 7)) & 1u) {
            prev = act[in_i++];
        }
        tile[i] = prev;
    }
}

// Stage 3 Encode: O(W) prefix-sum k* selection + ESC_SYM=63 AVX2 split + 64-sym 8-way rANS
template <typename PT>
inline size_t encode_stage3(const typename Trait<PT>::UT* __restrict z,
                            size_t m,
                            const SieveConfig& cfg,
                            uint8_t* __restrict out,
                            CodecWorkspace<PT>& ws,
                            SieveStats& stats) {
    using UT = typename Trait<PT>::UT;
    constexpr int W = Trait<PT>::W;
    using Clock = std::chrono::steady_clock;

    auto t0 = cfg.collect_timing ? Clock::now() : Clock::time_point{};

    uint8_t k_sub[MAX_SUBS];
    uint8_t* hi_buf = ws.hi_buf;
    uint8_t* lo_buf = ws.lo_buf;
    uint8_t* esc_buf = ws.esc_buf;

    size_t n_sb = (m + SUB_SIZE - 1) / SUB_SIZE;
    size_t lo_pos = 0;
    size_t esc_pos = 0;
    uint32_t esc_sb_mask = 0;

    for (size_t sb = 0; sb < n_sb; ++sb) {
        size_t off = sb * SUB_SIZE;
        size_t len = std::min(SUB_SIZE, m - off);
        const UT* zp = z + off;

        uint16_t hist[W + 1] = {0};
        int max_bl = 0;
        uint8_t bl_tmp[SUB_SIZE];
        size_t jb = 0;
#if defined(__AVX512CD__) && defined(__AVX512F__)
        if (cfg.enable_avx512) {
            if constexpr (sizeof(UT) == 4) {
                const __m512i v32 = _mm512_set1_epi32(32);
                for (; jb + 16 <= len; jb += 16) {
                    __m512i v = _mm512_loadu_si512(reinterpret_cast<const void*>(zp + jb));
                    __m512i bl = _mm512_sub_epi32(v32, _mm512_lzcnt_epi32(v));
                    __m128i b16 = _mm512_cvtepi32_epi8(bl);
                    _mm_storeu_si128(reinterpret_cast<__m128i*>(bl_tmp + jb), b16);
                }
            } else {
                const __m512i v64 = _mm512_set1_epi64(64);
                for (; jb + 8 <= len; jb += 8) {
                    __m512i v = _mm512_loadu_si512(reinterpret_cast<const void*>(zp + jb));
                    __m512i bl = _mm512_sub_epi64(v64, _mm512_lzcnt_epi64(v));
                    __m128i b8 = _mm512_cvtepi64_epi8(bl);
                    _mm_storel_epi64(reinterpret_cast<__m128i*>(bl_tmp + jb), b8);
                }
            }
        }
#endif
        for (; jb < len; ++jb) {
            bl_tmp[jb] = (uint8_t)Trait<PT>::bit_len(zp[jb]);
        }
        for (size_t j = 0; j < len; ++j) {
            int bl = (int)bl_tmp[j];
            ++hist[bl];
            if (bl > max_bl) max_bl = bl;
        }

        int k_star = max_bl;
        if (cfg.enable_split_k) {
            if (max_bl <= 5) {
                k_star = 0;
            } else {
                uint32_t pref_cnt[W + 1];
                uint32_t pref_bcnt[W + 1];
                pref_cnt[0] = hist[0];
                pref_bcnt[0] = 0;
                for (int b = 1; b <= max_bl; ++b) {
                    pref_cnt[b] = pref_cnt[b - 1] + hist[b];
                    pref_bcnt[b] = pref_bcnt[b - 1] + (uint32_t)b * hist[b];
                }

                uint32_t best_bits20 = ~0u;
                k_star = max_bl;
                for (int k = 0; k <= max_bl; ++k) {
                    int k_cap = std::min(max_bl, k);
                    int top_b = std::min(max_bl, k + 6);
                    uint32_t n_zero = pref_cnt[k_cap];
                    uint32_t n_mid = pref_cnt[top_b] - n_zero;
                    uint32_t sum_b_mid = pref_bcnt[top_b] - pref_bcnt[k_cap];
                    uint32_t n_esc = (uint32_t)len - pref_cnt[top_b];

                    uint32_t hi_bits20 = n_zero * 9u
                                       + (sum_b_mid - n_mid * (uint32_t)k) * 20u
                                       + n_mid * 23u;
                    int esc_bw = (W - k + 7) / 8;
                    uint32_t est20 = (uint32_t)len * (uint32_t)k * 20u + hi_bits20
                                   + n_esc * (uint32_t)(esc_bw * 160 + 80);
                    if (est20 < best_bits20) {
                        best_bits20 = est20;
                        k_star = k;
                    }
                }
            }
        }
        k_sub[sb] = (uint8_t)k_star;

        if (cfg.enable_split_k) {
            uint8_t* hp = hi_buf + off;
            int esc_bw = (W - k_star + 7) / 8;
            if (k_star == W) {
                std::memset(hp, 0, len);
            } else {
                size_t j = 0;
                bool has_esc = false;
                if constexpr (sizeof(UT) == 4) {
                    const __m256i v_msb = _mm256_set1_epi32((int)0x80000000u);
                    const __m256i v_62_off = _mm256_set1_epi32((int)(62u ^ 0x80000000u));
                    const __m256i shuf8 = _mm256_setr_epi8(
                        0, 4, 8, 12, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1,
                        0, 4, 8, 12, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1);
                    const __m128i vk = _mm_cvtsi32_si128(k_star);
                    for (; j + 8 <= len; j += 8) {
                        __m256i v = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(zp + j));
                        __m256i top = _mm256_srl_epi32(v, vk);
                        __m256i cmp = _mm256_cmpgt_epi32(_mm256_xor_si256(top, v_msb), v_62_off);
                        if (_mm256_testz_si256(cmp, cmp)) {
                            __m256i p = _mm256_shuffle_epi8(top, shuf8);
                            uint32_t lo4 = (uint32_t)_mm256_cvtsi256_si32(p);
                            uint32_t hi4 = (uint32_t)_mm256_extract_epi32(p, 4);
                            uint64_t pk = ((uint64_t)hi4 << 32) | lo4;
                            std::memcpy(hp + j, &pk, 8);
                        } else {
                            has_esc = true;
                            for (size_t t = 0; t < 8; ++t) {
                                UT top_s = zp[j + t] >> k_star;
                                if (top_s >= ESC_SYM) {
                                    hp[j + t] = ESC_SYM;
                                    for (int b = 0; b < esc_bw; ++b) {
                                        esc_buf[esc_pos++] = (uint8_t)(top_s >> (b * 8));
                                    }
                                } else {
                                    hp[j + t] = (uint8_t)top_s;
                                }
                            }
                        }
                    }
                } else {
                    const __m256i v_msb = _mm256_set1_epi64x((long long)0x8000000000000000ULL);
                    const __m256i v_62_off = _mm256_set1_epi64x((long long)(62ULL ^ 0x8000000000000000ULL));
                    const __m256i shuf4 = _mm256_setr_epi8(
                        0, 8, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1,
                        0, 8, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1);
                    const __m128i vk = _mm_cvtsi32_si128(k_star);
                    for (; j + 4 <= len; j += 4) {
                        __m256i v = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(zp + j));
                        __m256i top = _mm256_srl_epi64(v, vk);
                        __m256i cmp = _mm256_cmpgt_epi64(_mm256_xor_si256(top, v_msb), v_62_off);
                        if (_mm256_testz_si256(cmp, cmp)) {
                            __m256i p = _mm256_shuffle_epi8(top, shuf4);
                            uint16_t lo2 = (uint16_t)_mm256_cvtsi256_si32(p);
                            uint16_t hi2 = (uint16_t)_mm256_extract_epi16(p, 8);
                            uint32_t pk = (uint32_t)lo2 | ((uint32_t)hi2 << 16);
                            std::memcpy(hp + j, &pk, 4);
                        } else {
                            has_esc = true;
                            for (size_t t = 0; t < 4; ++t) {
                                UT top_s = zp[j + t] >> k_star;
                                if (top_s >= ESC_SYM) {
                                    hp[j + t] = ESC_SYM;
                                    for (int b = 0; b < esc_bw; ++b) {
                                        esc_buf[esc_pos++] = (uint8_t)(top_s >> (b * 8));
                                    }
                                } else {
                                    hp[j + t] = (uint8_t)top_s;
                                }
                            }
                        }
                    }
                }
                for (; j < len; ++j) {
                    UT top_s = zp[j] >> k_star;
                    if (top_s >= ESC_SYM) {
                        has_esc = true;
                        hp[j] = ESC_SYM;
                        for (int b = 0; b < esc_bw; ++b) {
                            esc_buf[esc_pos++] = (uint8_t)(top_s >> (b * 8));
                        }
                    } else {
                        hp[j] = (uint8_t)top_s;
                    }
                }
                if (has_esc) esc_sb_mask |= (1u << sb);
            }
        }

        if constexpr (sizeof(UT) == 4) {
            lo_pos += pack_lo_u32(zp, len, k_star, lo_buf + lo_pos);
        } else {
            lo_pos += pack_lo_u64(zp, len, k_star, lo_buf + lo_pos);
        }
    }

    if (cfg.collect_timing) {
        auto t1 = Clock::now();
        stats.t_enc_split += std::chrono::duration<double>(t1 - t0).count();
        t0 = t1;
    }

    size_t pos = 0;
    std::memcpy(out + pos, k_sub, n_sb);
    pos += n_sb;

    if (cfg.enable_split_k) {
        store_u32(out + pos, esc_sb_mask);
        pos += 4;
        if (cfg.enable_rans) {
            pos += rans_compress_u8(hi_buf, m, out + pos, ws.rscratch, 64, cfg.enable_huf4);
        } else {
            out[pos++] = 1; // RAW tag matching rans_decompress_u8
            std::memcpy(out + pos, hi_buf, m);
            pos += m;
        }
    }

    if (cfg.collect_timing) {
        stats.t_enc_rans += std::chrono::duration<double>(Clock::now() - t0).count();
    }

    std::memcpy(out + pos, lo_buf, lo_pos);
    pos += lo_pos;
    if (esc_pos > 0) {
        std::memcpy(out + pos, esc_buf, esc_pos);
        pos += esc_pos;
    }
    return pos;
}

template <typename PT>
inline DecodeStatus decode_stage3_safe(const uint8_t* __restrict in,
                                       size_t comp_avail,
                                       size_t m,
                                       bool has_split_hi,
                                       const SieveConfig& cfg,
                                       typename Trait<PT>::UT* __restrict z,
                                       DecodeWorkspace<PT>& ws,
                                       SieveStats& stats,
                                       size_t& consumed_out) noexcept {
    using UT = typename Trait<PT>::UT;
    constexpr int W = Trait<PT>::W;
    using Clock = std::chrono::steady_clock;

    consumed_out = 0;
    size_t n_sb = (m + SUB_SIZE - 1) / SUB_SIZE;
    if (comp_avail < n_sb) return DecodeStatus::TruncatedInput;
    const uint8_t* k_sub = in;
    for (size_t sb = 0; sb < n_sb; ++sb) {
        if (k_sub[sb] > W) return DecodeStatus::CorruptStream;
    }
    size_t pos = n_sb;

    uint32_t esc_sb_mask = 0;
    uint8_t* hi_buf = ws.hi_buf;
    if (has_split_hi) {
        if (comp_avail - pos < 4) return DecodeStatus::TruncatedInput;
        esc_sb_mask = load_u32(in + pos);
        pos += 4;
        auto t0 = cfg.collect_timing ? Clock::now() : Clock::time_point{};
        size_t rans_consumed = 0;
        if (!rans_decompress_u8_safe(in + pos, comp_avail - pos, m, hi_buf, ws.rscratch, rans_consumed)) {
            return DecodeStatus::CorruptStream;
        }
        pos += rans_consumed;
        if (cfg.collect_timing) stats.t_dec_rans += std::chrono::duration<double>(Clock::now() - t0).count();
    }

    auto t0 = cfg.collect_timing ? Clock::now() : Clock::time_point{};

    // Decode lo stream (note: skip memset for k==0 when has_split_hi && !has_esc!)
    for (size_t sb = 0; sb < n_sb; ++sb) {
        size_t off = sb * SUB_SIZE;
        size_t len = std::min(SUB_SIZE, m - off);
        int k = k_sub[sb];
        if (k == 0 && has_split_hi) continue; // k == 0 has 0 lo bytes; hi pass will fill z directly!
        size_t need_bytes = (sizeof(UT) == 4) ? packed_bytes_u32(len, k) : packed_bytes_u64(len, k);
        if (comp_avail - pos < need_bytes) return DecodeStatus::TruncatedInput;
        if constexpr (sizeof(UT) == 4) {
            pos += unpack_lo_u32(in + pos, len, k, z + off);
        } else {
            pos += unpack_lo_u64(in + pos, len, k, z + off);
        }
    }

    // Recombine hi + escapes: ALWAYS run branchless AVX2 Pass 1, then vpcmpeqb Pass 2 only if has_esc
    if (has_split_hi) {
        const __m256i v_esc = _mm256_set1_epi8((char)ESC_SYM);
        for (size_t sb = 0; sb < n_sb; ++sb) {
            size_t off = sb * SUB_SIZE;
            size_t len = std::min(SUB_SIZE, m - off);
            int k = k_sub[sb];
            const uint8_t* hp = hi_buf + off;
            UT* zp = z + off;
            bool has_esc = ((esc_sb_mask >> sb) & 1u) != 0;

            if (k == W) {
                continue;
            }

            // Pass 1: 100% branchless AVX2 combine (even when has_esc == true!)
            size_t j = 0;
            if constexpr (sizeof(UT) == 4) {
                if (k == 0) {
                    for (; j + 8 <= len; j += 8) {
                        __m128i hb = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(hp + j));
                        __m256i vh = _mm256_cvtepu8_epi32(hb);
                        _mm256_storeu_si256(reinterpret_cast<__m256i*>(zp + j), vh);
                    }
                    for (; j < len; ++j) zp[j] = (UT)hp[j];
                } else {
                    const __m128i vk = _mm_cvtsi32_si128(k);
                    for (; j + 8 <= len; j += 8) {
                        __m128i hb = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(hp + j));
                        __m256i vh = _mm256_sll_epi32(_mm256_cvtepu8_epi32(hb), vk);
                        __m256i vlo = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(zp + j));
                        _mm256_storeu_si256(reinterpret_cast<__m256i*>(zp + j), _mm256_or_si256(vlo, vh));
                    }
                    for (; j < len; ++j) zp[j] |= ((UT)hp[j] << k);
                }
            } else {
                if (k == 0) {
                    for (; j + 4 <= len; j += 4) {
                        uint32_t h4;
                        std::memcpy(&h4, hp + j, 4);
                        __m256i vh = _mm256_cvtepu8_epi64(_mm_cvtsi32_si128((int)h4));
                        _mm256_storeu_si256(reinterpret_cast<__m256i*>(zp + j), vh);
                    }
                    for (; j < len; ++j) zp[j] = (UT)hp[j];
                } else {
                    const __m128i vk = _mm_cvtsi32_si128(k);
                    for (; j + 4 <= len; j += 4) {
                        uint32_t h4;
                        std::memcpy(&h4, hp + j, 4);
                        __m256i vh = _mm256_sll_epi64(_mm256_cvtepu8_epi64(_mm_cvtsi32_si128((int)h4)), vk);
                        __m256i vlo = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(zp + j));
                        _mm256_storeu_si256(reinterpret_cast<__m256i*>(zp + j), _mm256_or_si256(vlo, vh));
                    }
                    for (; j < len; ++j) zp[j] |= ((UT)hp[j] << k);
                }
            }

            // Pass 2: 32-bytes/step AVX2 vpcmpeqb + vpmovmskb + ctz escape patcher
            if (has_esc) {
                size_t esc_bw = size_t((W - k + 7) / 8);
                UT lo_mask = (k == 0) ? (UT)0 : (((UT)1 << k) - 1);
                size_t ej = 0;
                for (; ej + 32 <= len; ej += 32) {
                    __m256i hv = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(hp + ej));
                    uint32_t emask = (uint32_t)_mm256_movemask_epi8(_mm256_cmpeq_epi8(hv, v_esc));
                    while (emask != 0) {
                        int bit = __builtin_ctz(emask);
                        emask &= emask - 1;
                        size_t idx = ej + (size_t)bit;
                        if (comp_avail - pos < esc_bw) return DecodeStatus::TruncatedInput;
                        UT top = 0;
                        for (size_t b = 0; b < esc_bw; ++b) top |= ((UT)in[pos++]) << (b * 8);
                        zp[idx] = (zp[idx] & lo_mask) | (top << k);
                    }
                }
                for (; ej < len; ++ej) {
                    if (hp[ej] == ESC_SYM) {
                        if (comp_avail - pos < esc_bw) return DecodeStatus::TruncatedInput;
                        UT top = 0;
                        for (size_t b = 0; b < esc_bw; ++b) top |= ((UT)in[pos++]) << (b * 8);
                        zp[ej] = (zp[ej] & lo_mask) | (top << k);
                    }
                }
            }
        }
    }
    if (cfg.collect_timing) {
        stats.t_dec_unpack += std::chrono::duration<double>(Clock::now() - t0).count();
    }
    consumed_out = pos;
    return DecodeStatus::Ok;
}

// Unconditionally saves and restores full 32-bit MXCSR (control bits + exception masks
// + sticky FP status flags) so callers experience zero MXCSR drift in any rounding/FTZ/DAZ mode.
struct ScopedCanonicalFPEnv {
    unsigned int saved_csr = 0;

    static constexpr unsigned int CANONICAL_MASK =
        _MM_ROUND_MASK | _MM_FLUSH_ZERO_MASK | 0x0040u; // MXCSR rounding (14:13), FTZ (15), DAZ (6)
    static constexpr unsigned int ALL_EXC_MASKS = 0x1F80u; // Mask IM/DM/ZM/OM/UM/PM inside codec

    ScopedCanonicalFPEnv() noexcept {
        saved_csr = _mm_getcsr();
        unsigned int canonical = (saved_csr & ~CANONICAL_MASK) | ALL_EXC_MASKS;
        if (canonical != saved_csr) {
            asm volatile("" ::: "memory");
            _mm_setcsr(canonical);
            asm volatile("" ::: "memory");
        }
    }

    ~ScopedCanonicalFPEnv() noexcept {
        asm volatile("" ::: "memory");
        _mm_setcsr(saved_csr);
        asm volatile("" ::: "memory");
    }

    ScopedCanonicalFPEnv(const ScopedCanonicalFPEnv&) = delete;
    ScopedCanonicalFPEnv& operator=(const ScopedCanonicalFPEnv&) = delete;
};

inline CodecWorkspace<float>* get_or_alloc_f32_ws(CodecWorkspace<double>& ws) noexcept {
    if (!ws.f32_ws) {
        ws.f32_ws.reset(new (std::nothrow) CodecWorkspace<float>());
    }
    return ws.f32_ws.get();
}

inline DecodeWorkspace<float>* get_or_alloc_f32_dec_ws(DecodeWorkspace<double>& ws) noexcept {
    if (!ws.f32_dec_ws) {
        ws.f32_dec_ws.reset(new (std::nothrow) DecodeWorkspace<float>());
    }
    return ws.f32_dec_ws.get();
}

template <typename PT>
inline bool try_f32_narrow(const typename Trait<PT>::UT* __restrict in,
                           size_t m_act,
                           size_t m_tile,
                           uint8_t ndims,
                           bool stream_col_demux,
                           uint8_t sieve_mode,
                           size_t td,
                           size_t th,
                           size_t tw,
                           const SieveConfig& cfg,
                           CodecWorkspace<PT>& ws,
                           SieveStats& stats,
                           size_t& out_bytes) noexcept {
    if constexpr (sizeof(typename Trait<PT>::UT) != 8) {
        (void)in; (void)m_act; (void)m_tile; (void)ndims; (void)stream_col_demux;
        (void)sieve_mode; (void)td; (void)th; (void)tw; (void)cfg; (void)ws; (void)stats; (void)out_bytes;
        return false;
    } else {
        if (m_act < 64) return false;
        ++stats.n_f32_narrow_probed;

        // 1. 64-sample fast probe: require >= 54/64 (~85%) bit-exact f64 <-> f32 roundtrip
        size_t step = m_act / 64;
        int hits = 0;
        for (size_t j = 0; j < 64; ++j) {
            uint64_t raw_u = in[j * step];
            double dv;
            std::memcpy(&dv, &raw_u, 8);
            if (std::isfinite(dv)) {
                float fv = (float)dv;
                double back = (double)fv;
                uint64_t back_u;
                std::memcpy(&back_u, &back, 8);
                if (back_u == raw_u) ++hits;
            }
        }
        if (hits < 54) return false;

        // 2. Full tile extraction + exception patch list (abort if > 12.5% exceptions)
        const size_t max_exc = m_act / 8;
        uint16_t n_exc = 0;
        uint32_t last_f32 = 0;
        for (size_t i = 0; i < m_act; ++i) {
            uint64_t raw_u = in[i];
            double dv;
            std::memcpy(&dv, &raw_u, 8);
            bool ok = false;
            uint32_t f32_u = 0;
            if (std::isfinite(dv)) {
                float fv = (float)dv;
                double back = (double)fv;
                uint64_t back_u;
                std::memcpy(&back_u, &back, 8);
                if (back_u == raw_u) {
                    std::memcpy(&f32_u, &fv, 4);
                    ok = true;
                }
            }
            if (ok) {
                ws.f32_vals[i] = f32_u;
                last_f32 = f32_u;
            } else {
                if (size_t(n_exc) >= max_exc) return false;
                ws.exc_idx[n_exc] = uint16_t(i);
                ws.exc_raw[n_exc] = raw_u;
                ++n_exc;
                ws.f32_vals[i] = last_f32;
            }
        }

        CodecWorkspace<float>* fws_ptr = get_or_alloc_f32_ws(ws);
        if (!fws_ptr) return false;
        ++stats.n_f32_narrow_tried;
        CodecWorkspace<float>& fws = *fws_ptr;

        to_ordered_vec<float>(ws.f32_vals, fws.ou, m_act);
        size_t pn = std::min<size_t>(m_act, 192);
        double best_score = score_residuals<float>(fws.ou, m_act);
        uint8_t inner_pred = PRED_RAW_OU;

        double sc_d1 = score_d1_probe<float>(fws.ou, pn, 1);
        if (sc_d1 < best_score) { best_score = sc_d1; inner_pred = PRED_D1; }
        double sc_d2 = score_d2_probe<float>(fws.ou, pn, 1);
        if (sc_d2 < best_score) { best_score = sc_d2; inner_pred = PRED_D2; }

        if (inner_pred == PRED_RAW_OU) std::memcpy(fws.z_best, fws.ou, m_act * sizeof(uint32_t));
        else if (inner_pred == PRED_D1) d1_encode<float>(fws.ou, fws.z_best, m_act, 1);
        else d2_encode<float>(fws.ou, fws.z_best, m_act, 1);

        if (cfg.enable_lorenzo && sieve_mode == SIEVE_NONE && m_act == m_tile) {
            if (ndims == 2 && !stream_col_demux && th >= 2 && tw >= 2) {
                lorenzo2d_encode<float>(fws.ou, fws.z_cand, fws.tmp1, th, tw);
                double sc_lor = score_residuals<float>(fws.z_cand, m_act, 1);
                if (sc_lor < best_score) {
                    best_score = sc_lor;
                    inner_pred = PRED_LOR2D;
                    std::memcpy(fws.z_best, fws.z_cand, m_act * sizeof(uint32_t));
                }
            } else if (ndims == 3 && td >= 2 && th >= 2 && tw >= 2) {
                lorenzo3d_encode<float>(fws.ou, fws.z_cand, fws.tmp1, fws.tmp2, td, th, tw);
                double sc_lor = score_residuals<float>(fws.z_cand, m_act, 1);
                if (sc_lor < best_score) {
                    best_score = sc_lor;
                    inner_pred = PRED_LOR3D;
                    std::memcpy(fws.z_best, fws.z_cand, m_act * sizeof(uint32_t));
                }
            }
        }

        size_t exc_hdr = 2 + size_t(n_exc) * (sizeof(uint16_t) + sizeof(uint64_t));
        if (exc_hdr + 1 >= sizeof(ws.f32_out)) return false;

        uint8_t* out = ws.f32_out;
        size_t pos = 0;
        store_u16(out + pos, n_exc); pos += 2;
        if (n_exc > 0) {
            std::memcpy(out + pos, ws.exc_idx, size_t(n_exc) * sizeof(uint16_t));
            pos += size_t(n_exc) * sizeof(uint16_t);
            std::memcpy(out + pos, ws.exc_raw, size_t(n_exc) * sizeof(uint64_t));
            pos += size_t(n_exc) * sizeof(uint64_t);
        }

        SieveStats dummy_stats;
        SieveConfig icfg = cfg;
        icfg.collect_timing = false;
        size_t flags_pos = pos++;
        size_t s3_len = encode_stage3<float>(fws.z_best, m_act, icfg, fws.blk_out, fws, dummy_stats);
        bool inner_split = cfg.enable_split_k;

        const uint8_t* payload_src = fws.blk_out;
        size_t payload_len = s3_len;

        if (cfg.enable_bplane && s3_len * 10 > m_act * sizeof(uint32_t) * 5) {
            size_t bp_len = 0;
            if (try_bplane_encode<float>(ws.f32_vals, m_act, fws, cfg.enable_huf4,
                                         payload_len, cfg.fast_candidate_gates, dummy_stats, bp_len)
                && bp_len < payload_len) {
                inner_pred = PRED_BPLANE;
                inner_split = false;
                payload_src = fws.bp_out;
                payload_len = bp_len;
            }
        }

        if (pos + payload_len > sizeof(ws.f32_out)) return false;
        out[flags_pos] = uint8_t((inner_pred & 15u) | ((inner_split ? 1u : 0u) << 6));
        std::memcpy(out + pos, payload_src, payload_len);
        pos += payload_len;
        out_bytes = pos;
        return true;
    }
}

template <typename PT>
inline DecodeStatus decode_f32_narrow_safe(const uint8_t* __restrict in,
                                           size_t comp_avail,
                                           size_t m_act,
                                           size_t m_tile,
                                           uint8_t ndims,
                                           bool stream_col_demux,
                                           size_t td,
                                           size_t th,
                                           size_t tw,
                                           typename Trait<PT>::UT* __restrict pred_out,
                                           DecodeWorkspace<PT>& ws,
                                           SieveStats& stats,
                                           const SieveConfig& cfg,
                                           size_t& consumed_out) noexcept {
    using Clock = std::chrono::steady_clock;
    consumed_out = 0;
    if constexpr (sizeof(typename Trait<PT>::UT) != 8) {
        (void)in; (void)comp_avail; (void)m_act; (void)m_tile; (void)ndims;
        (void)stream_col_demux; (void)td; (void)th; (void)tw;
        (void)pred_out; (void)ws; (void)stats; (void)cfg;
        return DecodeStatus::CorruptStream;
    } else {
        if (comp_avail < 3) return DecodeStatus::TruncatedInput;
        uint16_t n_exc = load_u16(in);
        size_t pos = 2;
        if (size_t(n_exc) > m_act) return DecodeStatus::CorruptStream;
        const uint8_t* exc_idx_ptr = nullptr;
        const uint8_t* exc_raw_ptr = nullptr;
        if (n_exc > 0) {
            size_t need_exc = size_t(n_exc) * (sizeof(uint16_t) + sizeof(uint64_t));
            if (comp_avail - pos < need_exc) return DecodeStatus::TruncatedInput;
            exc_idx_ptr = in + pos;
            pos += size_t(n_exc) * sizeof(uint16_t);
            exc_raw_ptr = in + pos;
            pos += size_t(n_exc) * sizeof(uint64_t);
            for (uint16_t e = 0; e < n_exc; ++e) {
                if (load_u16(exc_idx_ptr + e * 2) >= m_act) return DecodeStatus::CorruptStream;
            }
        }
        if (pos >= comp_avail) return DecodeStatus::TruncatedInput;
        uint8_t iflags = in[pos++];
        if ((iflags & 0xB0u) != 0) return DecodeStatus::CorruptStream;
        uint8_t inner_pred = iflags & 15u;
        bool inner_split = ((iflags >> 6) & 1u) != 0;

        DecodeWorkspace<float>* fws_ptr = get_or_alloc_f32_dec_ws(ws);
        if (!fws_ptr) return DecodeStatus::CorruptStream;
        DecodeWorkspace<float>& fws = *fws_ptr;

        size_t used = 0;
        if (inner_pred == PRED_BPLANE) {
            if (inner_split) return DecodeStatus::CorruptStream;
            DecodeStatus st = decode_bplane_safe<float>(
                in + pos, comp_avail - pos, m_act, fws.tile, fws, stats, cfg, used);
            if (st != DecodeStatus::Ok) return st;
            pos += used;
        } else {
            if (!(inner_pred == PRED_RAW_OU || inner_pred == PRED_D1 || inner_pred == PRED_D2 ||
                  inner_pred == PRED_LOR2D || inner_pred == PRED_LOR3D)) {
                return DecodeStatus::CorruptStream;
            }
            if ((inner_pred == PRED_LOR2D && (m_act != m_tile || td != 1 || ndims != 2 || stream_col_demux || th * tw != m_act)) ||
                (inner_pred == PRED_LOR3D && (m_act != m_tile || ndims != 3 || td * th * tw != m_act))) {
                return DecodeStatus::CorruptStream;
            }
            DecodeStatus st3 = decode_stage3_safe<float>(
                in + pos, comp_avail - pos, m_act, inner_split, cfg, fws.z_best, fws, stats, used);
            if (st3 != DecodeStatus::Ok) return st3;
            pos += used;

            auto t0 = cfg.collect_timing ? Clock::now() : Clock::time_point{};
            if (inner_pred == PRED_RAW_OU) std::memcpy(fws.ou, fws.z_best, m_act * sizeof(uint32_t));
            else if (inner_pred == PRED_D1) d1_decode<float>(fws.z_best, fws.ou, m_act, 1);
            else if (inner_pred == PRED_D2) d2_decode<float>(fws.z_best, fws.ou, m_act, 1);
            else if (inner_pred == PRED_LOR2D) lorenzo2d_decode<float>(fws.z_best, fws.ou, th, tw);
            else lorenzo3d_decode<float>(fws.z_best, fws.ou, td, th, tw);
            from_ordered_vec<float>(fws.ou, fws.tile, m_act);
            if (cfg.collect_timing) stats.t_dec_pred += std::chrono::duration<double>(Clock::now() - t0).count();
        }

        // Widen f32 -> f64 (AVX2 4 elements per step + scalar tail), then patch exceptions
        auto t0_w = cfg.collect_timing ? Clock::now() : Clock::time_point{};
        const float* __restrict fsrc = reinterpret_cast<const float*>(fws.tile);
        double* __restrict ddst = reinterpret_cast<double*>(pred_out);
        size_t i = 0;
        for (; i + 4 <= m_act; i += 4) {
            __m128 vf = _mm_loadu_ps(fsrc + i);
            __m256d vd = _mm256_cvtps_pd(vf);
            _mm256_storeu_pd(ddst + i, vd);
        }
        for (; i < m_act; ++i) ddst[i] = (double)fsrc[i];

        for (uint16_t e = 0; e < n_exc; ++e) {
            uint16_t idx = load_u16(exc_idx_ptr + e * 2);
            std::memcpy(pred_out + idx, exc_raw_ptr + e * sizeof(uint64_t), sizeof(uint64_t));
        }
        if (cfg.collect_timing) stats.t_dec_pred += std::chrono::duration<double>(Clock::now() - t0_w).count();
        consumed_out = pos;
        return DecodeStatus::Ok;
    }
}

struct TileDesc {
    size_t y0 = 0;
    size_t x0 = 0;
    size_t z0 = 0;
    size_t th = 1;
    size_t tw = 1;
    size_t td = 1;
    size_t m = 0;
    size_t off1d = 0;
    size_t col_id = 0;
};

inline size_t ceil_div_pos(size_t a, size_t b) noexcept {
    return (a - 1) / b + 1;
}

inline void build_tile_plan(uint8_t ndims,
                            const uint32_t dims[3],
                            size_t n_elems,
                            bool stream_col_demux,
                            std::vector<TileDesc>& plan) {
    plan.clear();
    if (n_elems == 0) return;
    if (ndims == 1) {
        size_t n_tiles = ceil_div_pos(n_elems, BLK_SIZE);
        plan.reserve(n_tiles);
        for (size_t t = 0; t < n_tiles; ++t) {
            size_t off = t * BLK_SIZE;
            size_t m = std::min(BLK_SIZE, n_elems - off);
            plan.push_back(TileDesc{0, 0, 0, 1, m, 1, m, off, 0});
        }
    } else if (ndims == 2) {
        size_t ny = dims[0], nx = dims[1];
        if (stream_col_demux) {
            size_t n_rb = ceil_div_pos(ny, BLK_SIZE);
            plan.reserve(n_rb * nx);
            for (size_t rb = 0; rb < n_rb; ++rb) {
                size_t y0 = rb * BLK_SIZE;
                size_t len = std::min<size_t>(BLK_SIZE, ny - y0);
                for (size_t col = 0; col < nx; ++col) {
                    plan.push_back(TileDesc{y0, col, 0, len, 1, 1, len, y0, col});
                }
            }
        } else {
            size_t tile_w_step = std::min<size_t>(128, nx);
            size_t tile_h_step = std::max<size_t>(1, BLK_SIZE / std::max<size_t>(1, tile_w_step));
            size_t n_ty = ceil_div_pos(ny, tile_h_step);
            size_t n_tx = ceil_div_pos(nx, tile_w_step);
            plan.reserve(n_ty * n_tx);
            for (size_t ty = 0; ty < n_ty; ++ty) {
                size_t y0 = ty * tile_h_step;
                size_t th = std::min(tile_h_step, ny - y0);
                for (size_t tx = 0; tx < n_tx; ++tx) {
                    size_t x0 = tx * tile_w_step;
                    size_t tw = std::min(tile_w_step, nx - x0);
                    plan.push_back(TileDesc{y0, x0, 0, th, tw, 1, th * tw, 0, 0});
                }
            }
        }
    } else {
        size_t nz = dims[0], ny = dims[1], nx = dims[2];
        size_t n_tz = ceil_div_pos(nz, 32);
        size_t n_ty = ceil_div_pos(ny, 16);
        size_t n_tx = ceil_div_pos(nx, 16);
        plan.reserve(n_tz * n_ty * n_tx);
        for (size_t tz = 0; tz < n_tz; ++tz) {
            size_t z0 = tz * 32;
            size_t td = std::min<size_t>(32, nz - z0);
            for (size_t ty = 0; ty < n_ty; ++ty) {
                size_t y0 = ty * 16;
                size_t th = std::min<size_t>(16, ny - y0);
                for (size_t tx = 0; tx < n_tx; ++tx) {
                    size_t x0 = tx * 16;
                    size_t tw = std::min<size_t>(16, nx - x0);
                    plan.push_back(TileDesc{y0, x0, z0, th, tw, td, td * th * tw, 0, 0});
                }
            }
        }
    }
}

template <typename UT>
inline void copy_tile_in(const UT* __restrict raw_src,
                         uint8_t ndims,
                         const uint32_t dims[3],
                         bool stream_col_demux,
                         const TileDesc& d,
                         UT* __restrict tile) noexcept {
    if (ndims == 1) {
        std::memcpy(tile, raw_src + d.off1d, d.m * sizeof(UT));
    } else if (ndims == 2) {
        size_t nx = dims[1];
        if (stream_col_demux) {
            for (size_t r = 0; r < d.th; ++r) {
                tile[r] = raw_src[(d.y0 + r) * nx + d.col_id];
            }
        } else {
            for (size_t y = 0; y < d.th; ++y) {
                std::memcpy(tile + y * d.tw, raw_src + (d.y0 + y) * nx + d.x0, d.tw * sizeof(UT));
            }
        }
    } else {
        size_t ny = dims[1], nx = dims[2];
        for (size_t zz = 0; zz < d.td; ++zz) {
            for (size_t y = 0; y < d.th; ++y) {
                std::memcpy(tile + (zz * d.th + y) * d.tw,
                            raw_src + ((d.z0 + zz) * ny + (d.y0 + y)) * nx + d.x0,
                            d.tw * sizeof(UT));
            }
        }
    }
}

template <typename UT>
inline void copy_tile_out(const UT* __restrict tile,
                          uint8_t ndims,
                          const uint32_t dims[3],
                          bool stream_col_demux,
                          const TileDesc& d,
                          UT* __restrict raw_dst) noexcept {
    if (ndims == 1) {
        std::memcpy(raw_dst + d.off1d, tile, d.m * sizeof(UT));
    } else if (ndims == 2) {
        size_t nx = dims[1];
        if (stream_col_demux) {
            for (size_t r = 0; r < d.th; ++r) {
                raw_dst[(d.y0 + r) * nx + d.col_id] = tile[r];
            }
        } else {
            for (size_t y = 0; y < d.th; ++y) {
                std::memcpy(raw_dst + (d.y0 + y) * nx + d.x0, tile + y * d.tw, d.tw * sizeof(UT));
            }
        }
    } else {
        size_t ny = dims[1], nx = dims[2];
        for (size_t zz = 0; zz < d.td; ++zz) {
            for (size_t y = 0; y < d.th; ++y) {
                std::memcpy(raw_dst + ((d.z0 + zz) * ny + (d.y0 + y)) * nx + d.x0,
                            tile + (zz * d.th + y) * d.tw,
                            d.tw * sizeof(UT));
            }
        }
    }
}

inline void merge_stats(SieveStats& dst, const SieveStats& s) noexcept {
    dst.n_blocks += s.n_blocks;
    dst.n_const += s.n_const;
    dst.n_raw += s.n_raw;
    dst.n_sieve_dom += s.n_sieve_dom;
    dst.n_sieve_rep += s.n_sieve_rep;
    dst.sieved_elems += s.sieved_elems;
    dst.total_elems += s.total_elems;
    dst.n_dec += s.n_dec;
    dst.n_raw_ou += s.n_raw_ou;
    dst.n_d1 += s.n_d1;
    dst.n_d2 += s.n_d2;
    dst.n_lor2d += s.n_lor2d;
    dst.n_lor3d += s.n_lor3d;
    dst.n_dict += s.n_dict;
    dst.n_bplane += s.n_bplane;
    dst.n_f32_narrow += s.n_f32_narrow;
    dst.n_dict10 += s.n_dict10;
    dst.n_bplane_probed += s.n_bplane_probed;
    dst.n_bplane_tried += s.n_bplane_tried;
    dst.n_dict10_probed += s.n_dict10_probed;
    dst.n_dict10_tried += s.n_dict10_tried;
    dst.n_f32_narrow_probed += s.n_f32_narrow_probed;
    dst.n_f32_narrow_tried += s.n_f32_narrow_tried;
    dst.n_tz_blocks += s.n_tz_blocks;
    dst.tz_bits_sum += s.tz_bits_sum;
    dst.t_enc_sieve += s.t_enc_sieve;
    dst.t_enc_pred += s.t_enc_pred;
    dst.t_enc_split += s.t_enc_split;
    dst.t_enc_rans += s.t_enc_rans;
    dst.t_dec_rans += s.t_dec_rans;
    dst.t_dec_unpack += s.t_dec_unpack;
    dst.t_dec_pred += s.t_dec_pred;
    dst.t_dec_sieve += s.t_dec_sieve;
}

struct Sf04Index {
    uint8_t dtype = 0;
    uint8_t ndims = 0;
    bool stream_bswap = false;
    bool stream_col_demux = false;
    size_t n_elems = 0;
    uint32_t dims[3] = {1, 1, 1};
    size_t hdr_size = 0;
    size_t footer_start = 0;
    size_t n_tiles = 0;
    const uint8_t* offsets_ptr = nullptr;

    inline uint64_t tile_begin(size_t t) const noexcept {
        return load_u64(offsets_ptr + t * 8);
    }
    inline uint64_t tile_end(size_t t) const noexcept {
        return load_u64(offsets_ptr + (t + 1) * 8);
    }
};

template <typename PT>
inline DecodeStatus parse_sf04_index(const uint8_t* comp,
                                     size_t comp_bytes,
                                     Sf04Index& idx) noexcept {
    if (comp == nullptr || comp_bytes < 20) return DecodeStatus::TruncatedInput;
    if (std::memcmp(comp, "SF04", 4) != 0) return DecodeStatus::InvalidMagic;
    idx.dtype = comp[4];
    if (idx.dtype != Trait<PT>::dtype_id) return DecodeStatus::DtypeMismatch;
    idx.ndims = comp[5];
    if (idx.ndims < 1 || idx.ndims > 3) return DecodeStatus::InvalidDims;
    uint8_t stream_flags = comp[6];
    idx.stream_bswap = (stream_flags & 1u) != 0;
    idx.stream_col_demux = (stream_flags & 2u) != 0;
    if (idx.stream_col_demux && idx.ndims != 2) return DecodeStatus::InvalidDims;
    if ((stream_flags & ~3u) != 0) return DecodeStatus::CorruptStream;

    idx.hdr_size = 16 + size_t(idx.ndims) * 4;
    if (comp_bytes < idx.hdr_size + 20) return DecodeStatus::TruncatedInput;

    uint64_t raw_nelems = load_u64(comp + 8);
    if (raw_nelems > std::numeric_limits<size_t>::max()) return DecodeStatus::InvalidDims;
    idx.n_elems = size_t(raw_nelems);

    for (uint8_t d = 0; d < idx.ndims; ++d) {
        idx.dims[d] = load_u32(comp + 16 + size_t(d) * 4);
    }
    if (idx.ndims == 1) {
        if (idx.n_elems <= 0xFFFFFFFFULL && idx.dims[0] != idx.n_elems) return DecodeStatus::InvalidDims;
    } else {
        unsigned __int128 prod = 1;
        for (uint8_t d = 0; d < idx.ndims; ++d) prod *= idx.dims[d];
        if (prod != (unsigned __int128)idx.n_elems) return DecodeStatus::InvalidDims;
    }

    // Compute exact expected tile count cleanly from dims (overflow-free across full 64-bit range)
    size_t exp_tiles = 0;
    if (idx.n_elems > 0) {
        if (idx.ndims == 1) {
            exp_tiles = ceil_div_pos(idx.n_elems, BLK_SIZE);
        } else if (idx.ndims == 2) {
            size_t ny = idx.dims[0], nx = idx.dims[1];
            if (idx.stream_col_demux) {
                exp_tiles = ceil_div_pos(ny, BLK_SIZE) * nx;
            } else {
                size_t tw = std::min<size_t>(128, nx);
                size_t th = std::max<size_t>(1, BLK_SIZE / std::max<size_t>(1, tw));
                exp_tiles = ceil_div_pos(ny, th) * ceil_div_pos(nx, tw);
            }
        } else {
            size_t nz = idx.dims[0], ny = idx.dims[1], nx = idx.dims[2];
            exp_tiles = ceil_div_pos(nz, 32) * ceil_div_pos(ny, 16) * ceil_div_pos(nx, 16);
        }
    }

    if (std::memcmp(comp + comp_bytes - 4, "S4IX", 4) != 0) return DecodeStatus::CorruptStream;
    uint64_t raw_ntiles = load_u64(comp + comp_bytes - 12);
    if (raw_ntiles != uint64_t(exp_tiles)) return DecodeStatus::CorruptStream;
    idx.n_tiles = exp_tiles;

    if (idx.n_tiles > (comp_bytes - idx.hdr_size - 20) / 8) return DecodeStatus::TruncatedInput;
    size_t footer_bytes = (idx.n_tiles + 1) * 8 + 12;
    if (comp_bytes - idx.hdr_size < footer_bytes) return DecodeStatus::TruncatedInput;
    idx.footer_start = comp_bytes - footer_bytes;
    idx.offsets_ptr = comp + idx.footer_start;

    uint64_t prev_off = load_u64(idx.offsets_ptr);
    if (prev_off != uint64_t(idx.hdr_size)) return DecodeStatus::CorruptStream;
    for (size_t t = 0; t < idx.n_tiles; ++t) {
        uint64_t nxt = load_u64(idx.offsets_ptr + (t + 1) * 8);
        if (nxt <= prev_off || nxt > uint64_t(idx.footer_start)) return DecodeStatus::CorruptStream;
        prev_off = nxt;
    }
    if (prev_off != uint64_t(idx.footer_start)) return DecodeStatus::CorruptStream;
    return DecodeStatus::Ok;
}

template <typename PT>
inline size_t encode_tile_core(size_t m,
                               size_t th,
                               size_t tw,
                               size_t td,
                               uint8_t ndims,
                               bool stream_bswap,
                               bool stream_col_demux,
                               const SieveConfig& cfg,
                               CodecWorkspace<PT>& ws,
                               SieveStats& stats,
                               uint8_t* __restrict dst) {
    using UT = typename Trait<PT>::UT;
    using ST = typename Trait<PT>::ST;
    using Clock = std::chrono::steady_clock;

    ++stats.n_blocks;
    auto t_stage = cfg.collect_timing ? Clock::now() : Clock::time_point{};

    UT* tile = ws.tile;
    if (stream_bswap) bswap_vec<PT>(tile, m);
    UT* act = ws.act;
    UT* ou = ws.ou;
    UT* z_cand = ws.z_cand;
    UT* z_best = ws.z_best;

    // 0. CONST check
    UT first_v = tile[0];
    bool is_const = true;
    for (size_t i = 1; i < m; ++i) {
        if (tile[i] != first_v) { is_const = false; break; }
    }
    if (is_const) {
        ++stats.n_const;
        stats.sieved_elems += m;
        dst[0] = BLK_CONST;
        std::memcpy(dst + 1, &first_v, sizeof(UT));
        return 1 + sizeof(UT);
    }

    // 1. Stage 1: Sentinel / Repeat Sieve
    uint8_t sieve_mode = SIEVE_NONE;
    UT v_dom = 0;
    size_t m_act = m;
    const UT* stage2_in = tile;
    size_t mask_comp_len = 0;

    if (cfg.enable_sieve && m >= 64) {
        UT samples[64];
        size_t n_samp = 0;
        size_t step = std::max<size_t>(1, m / 64);
        for (size_t i = 0; i < m && n_samp < 64; i += step) samples[n_samp++] = tile[i];
        UT best_cand = 0;
        int best_sc = 0;
        for (size_t a = 0; a < n_samp; ++a) {
            UT c = samples[a];
            int sc = 0;
            for (size_t b = a; b < n_samp; ++b) sc += (samples[b] == c);
            if (sc > best_sc) { best_sc = sc; best_cand = c; }
        }

        size_t dom_cnt = 0;
        size_t rep_cnt = 0;
        for (size_t i = 0; i < m; ++i) {
            dom_cnt += (tile[i] == best_cand);
            rep_cnt += (i > 0 && tile[i] == tile[i - 1]);
        }

        size_t thresh = (ndims >= 2) ? (m * 20 / 100) : (m * 15 / 100);
        if (std::max(dom_cnt, rep_cnt) >= thresh) {
            std::memset(ws.mask_bytes, 0, (m + 7) / 8);
            if (dom_cnt >= rep_cnt) {
                sieve_mode = SIEVE_DOM;
                v_dom = best_cand;
                ++stats.n_sieve_dom;
                stats.sieved_elems += dom_cnt;
                for (size_t i = 0; i < m; ++i) {
                    if (tile[i] != v_dom) ws.mask_bytes[i >> 3] |= (uint8_t)(1u << (i & 7));
                }
            } else {
                sieve_mode = SIEVE_REP;
                ++stats.n_sieve_rep;
                stats.sieved_elems += rep_cnt;
                ws.mask_bytes[0] |= 1u;
                for (size_t i = 1; i < m; ++i) {
                    if (tile[i] != tile[i - 1]) ws.mask_bytes[i >> 3] |= (uint8_t)(1u << (i & 7));
                }
            }
            m_act = compact_sieve<PT>(tile, m, ws.mask_bytes, act, cfg.enable_avx512);
            stage2_in = act;
            mask_comp_len = rans_compress_u8(ws.mask_bytes, (m + 7) / 8, ws.mask_comp_buf, ws.rscratch, 256, false);
        }
    }

    if (cfg.collect_timing) {
        auto t1 = Clock::now();
        stats.t_enc_sieve += std::chrono::duration<double>(t1 - t_stage).count();
        t_stage = t1;
    }

    // 2. Stage 2: Tile-Independent Block-Adaptive Predictor (+ TZ Strip + Dict/Dict10 + F32Narrow + BPlane)
    uint8_t best_pred = PRED_RAW_OU;
    uint8_t best_stride = 1;
    uint8_t best_dec_exp = 0;
    uint16_t best_n_exc = 0;
    int tz = 0;

    // Reset per-tile adaptive hints for bit-exact multi-core determinism in SF04
    size_t cand_sa = 2;
    size_t cand_sb = 5;

    if (m_act > 0) {
        if (cfg.enable_tz_strip && m_act >= 16) {
            tz = detect_tz_bits<PT>(stage2_in, m_act);
            if (tz < 2) tz = 0;
        }
        to_ordered_vec<PT>(stage2_in, ou, m_act);
        if (tz > 0) {
            for (size_t i = 0; i < m_act; ++i) ou[i] >>= tz;
        }

        if (cfg.enable_blind_stride && (ndims == 1 || stream_col_demux) && m_act >= 256) {
            size_t pn_probe = std::min<size_t>(m_act, 256);
            static constexpr size_t CANDS[] = {
                2, 3, 4, 5, 6, 7, 8, 9, 10, 12, 14, 15, 16, 18, 20, 24, 25, 28, 30, 32,
                36, 40, 45, 48, 50, 60, 64, 72, 80, 96, 100, 120, 128
            };
            double best1 = 1e9, best2 = 1e9;
            size_t s1 = 2, s2 = 5;
            for (size_t sc : CANDS) {
                if (sc + 32 >= pn_probe) break;
                double v = score_d1_probe<PT>(ou, pn_probe, sc);
                if (v < best1) {
                    best2 = best1; s2 = s1;
                    best1 = v; s1 = sc;
                } else if (v < best2) {
                    best2 = v; s2 = sc;
                }
            }
            cand_sa = s1;
            cand_sb = s2;
        }

        size_t pn = std::min<size_t>(m_act, 192);
        double best_score = score_residuals<PT>(ou, m_act);
        best_pred = PRED_RAW_OU;

        double sc_d1_1 = score_d1_probe<PT>(ou, pn, 1);
        if (sc_d1_1 < best_score) { best_score = sc_d1_1; best_pred = PRED_D1; best_stride = 1; }

        double sc_d2_1 = score_d2_probe<PT>(ou, pn, 1);
        if (sc_d2_1 < best_score) { best_score = sc_d2_1; best_pred = PRED_D2; best_stride = 1; }

        if (cfg.enable_blind_stride && (ndims == 1 || stream_col_demux)) {
            for (size_t s_cand : {cand_sa, cand_sb}) {
                if (s_cand <= 1 || s_cand > 255) continue;
                double sc1 = score_d1_probe<PT>(ou, pn, s_cand);
                if (sc1 < best_score) { best_score = sc1; best_pred = PRED_D1; best_stride = (uint8_t)s_cand; }
                double sc2 = score_d2_probe<PT>(ou, pn, s_cand);
                if (sc2 < best_score) { best_score = sc2; best_pred = PRED_D2; best_stride = (uint8_t)s_cand; }
            }
        } else if (cfg.enable_blind_stride && ndims == 2 && !stream_col_demux && sieve_mode == SIEVE_NONE && tw > 1 && tw <= 128) {
            size_t pn_v = std::min<size_t>(m_act, std::max<size_t>(512, tw * 4));
            double sc1 = score_d1_probe<PT>(ou, pn_v, tw);
            if (sc1 < best_score) { best_score = sc1; best_pred = PRED_D1; best_stride = (uint8_t)tw; }
            double sc2 = score_d2_probe<PT>(ou, pn_v, tw);
            if (sc2 < best_score) { best_score = sc2; best_pred = PRED_D2; best_stride = (uint8_t)tw; }
        }

        if (best_pred == PRED_RAW_OU) std::memcpy(z_best, ou, m_act * sizeof(UT));
        else if (best_pred == PRED_D1) d1_encode<PT>(ou, z_best, m_act, best_stride);
        else if (best_pred == PRED_D2) d2_encode<PT>(ou, z_best, m_act, best_stride);

        if (cfg.enable_lorenzo && sieve_mode == SIEVE_NONE) {
            if (ndims == 2 && !stream_col_demux && th >= 2 && tw >= 2) {
                lorenzo2d_encode<PT>(ou, z_cand, ws.tmp1, th, tw);
                double sc_lor = score_residuals<PT>(z_cand, m_act, 1);
                if (sc_lor < best_score) {
                    best_score = sc_lor;
                    best_pred = PRED_LOR2D;
                    std::memcpy(z_best, z_cand, m_act * sizeof(UT));
                }
            } else if (ndims == 3 && td >= 2 && th >= 2 && tw >= 2) {
                lorenzo3d_encode<PT>(ou, z_cand, ws.tmp1, ws.tmp2, td, th, tw);
                double sc_lor = score_residuals<PT>(z_cand, m_act, 1);
                if (sc_lor < best_score) {
                    best_score = sc_lor;
                    best_pred = PRED_LOR3D;
                    std::memcpy(z_best, z_cand, m_act * sizeof(UT));
                }
            }
        }

        // Decimal mode
        if (cfg.enable_dec && m_act >= 64) {
            int best_e = -1, best_hits = 0;
            size_t pstep = m_act / 32;
            auto test_exp = [&](int e) -> int {
                double scale = POW10[e];
                int hits = 0;
                for (size_t j = 0; j < 32; ++j) {
                    UT raw_u = stage2_in[j * pstep];
                    PT xv; std::memcpy(&xv, &raw_u, sizeof(PT));
                    if (!std::isfinite(xv)) continue;
                    double sc = (double)xv * scale;
                    if (std::fabs(sc) > Trait<PT>::max_dec_scaled) continue;
                    ST q_st = (ST)std::llrint(sc);
                    PT rec = (PT)((double)q_st / scale);
                    UT rec_u; std::memcpy(&rec_u, &rec, sizeof(UT));
                    if (rec_u == raw_u) ++hits;
                }
                return hits;
            };
            for (int e = 0; e <= Trait<PT>::max_dec_exp; ++e) {
                int h = test_exp(e);
                if (h > best_hits) { best_hits = h; best_e = e; }
                if (best_hits == 32) break;
            }
            if (best_hits >= 26 && best_e >= 0) {
                double scale = POW10[best_e];
                uint16_t n_exc = 0;
                ST prev_q = 0;
                size_t i = 0;
                if constexpr (sizeof(UT) == 4) {
                    const __m256d vscale = _mm256_set1_pd(scale);
                    const __m256d vmax = _mm256_set1_pd(Trait<float>::max_dec_scaled);
                    const __m256d vabs_mask = _mm256_castsi256_pd(_mm256_set1_epi64x(0x7FFFFFFFFFFFFFFFLL));
                    for (; i + 4 <= m_act; i += 4) {
                        __m128 vf = _mm_loadu_ps(reinterpret_cast<const float*>(stage2_in + i));
                        __m256d xd = _mm256_cvtps_pd(vf);
                        __m256d sc = _mm256_mul_pd(xd, vscale);
                        __m256d abs_sc = _mm256_and_pd(sc, vabs_mask);
                        __m256d rng_ok = _mm256_cmp_pd(abs_sc, vmax, _CMP_LE_OQ);
                        if (_mm256_movemask_pd(rng_ok) == 0xF) {
                            __m256d qd = _mm256_round_pd(sc, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
                            __m128i qi = _mm256_cvttpd_epi32(qd);
                            __m256d qd2 = _mm256_cvtepi32_pd(qi);
                            __m128 recf = _mm256_cvtpd_ps(_mm256_div_pd(qd2, vscale));
                            __m128i eq = _mm_cmpeq_epi32(_mm_castps_si128(vf), _mm_castps_si128(recf));
                            if (_mm_movemask_epi8(eq) == 0xFFFF) {
                                int32_t qs[4];
                                std::memcpy(qs, &qi, 16);
                                for (int t = 0; t < 4; ++t) {
                                    UT dq = (UT)(qs[t] - prev_q);
                                    z_cand[i + t] = Trait<float>::zigzag(dq);
                                    prev_q = qs[t];
                                }
                                continue;
                            }
                        }
                        for (size_t t = 0; t < 4; ++t) {
                            UT raw_u = stage2_in[i + t];
                            float xv; std::memcpy(&xv, &raw_u, 4);
                            bool ok = false;
                            int32_t q_st = 0;
                            if (std::isfinite(xv)) {
                                double sc_s = (double)xv * scale;
                                if (std::fabs(sc_s) <= Trait<float>::max_dec_scaled) {
                                    q_st = (int32_t)std::llrint(sc_s);
                                    float rec = (float)((double)q_st / scale);
                                    UT rec_u; std::memcpy(&rec_u, &rec, 4);
                                    ok = (rec_u == raw_u);
                                }
                            }
                            if (ok) {
                                z_cand[i + t] = Trait<float>::zigzag((UT)(q_st - prev_q));
                                prev_q = q_st;
                            } else {
                                ws.exc_idx[n_exc] = (uint16_t)(i + t);
                                ws.exc_raw[n_exc] = raw_u;
                                ++n_exc;
                                z_cand[i + t] = 0;
                            }
                        }
                    }
                }
                for (; i < m_act; ++i) {
                    UT raw_u = stage2_in[i];
                    PT xv; std::memcpy(&xv, &raw_u, sizeof(PT));
                    bool ok = false;
                    ST q_st = 0;
                    if (std::isfinite(xv)) {
                        double sc = (double)xv * scale;
                        if (std::fabs(sc) <= Trait<PT>::max_dec_scaled) {
                            q_st = (ST)std::llrint(sc);
                            PT rec = (PT)((double)q_st / scale);
                            UT rec_u; std::memcpy(&rec_u, &rec, sizeof(UT));
                            ok = (rec_u == raw_u);
                        }
                    }
                    if (ok) {
                        UT dq = (UT)(q_st - prev_q);
                        z_cand[i] = Trait<PT>::zigzag(dq);
                        prev_q = q_st;
                    } else {
                        ws.exc_idx[n_exc] = (uint16_t)i;
                        ws.exc_raw[n_exc] = raw_u;
                        ++n_exc;
                        z_cand[i] = 0;
                    }
                }
                double dec_score = score_residuals<PT>(z_cand, m_act, 0)
                                 + ((double)n_exc * (double)(2 + sizeof(UT)) * 8.0) / (double)m_act;
                if (dec_score + 0.5 < best_score) {
                    best_pred = PRED_DEC;
                    best_dec_exp = (uint8_t)best_e;
                    best_n_exc = n_exc;
                    std::memcpy(z_best, z_cand, m_act * sizeof(UT));
                }
            }
        }
    }

    if (cfg.collect_timing) {
        stats.t_enc_pred += std::chrono::duration<double>(Clock::now() - t_stage).count();
    }

    size_t bp = 1;
    if (sieve_mode != SIEVE_NONE) {
        if (sieve_mode == SIEVE_DOM) {
            std::memcpy(ws.blk_out + bp, &v_dom, sizeof(UT));
            bp += sizeof(UT);
        }
        store_u16(ws.blk_out + bp, (uint16_t)m_act); bp += 2;
        std::memcpy(ws.blk_out + bp, ws.mask_comp_buf, mask_comp_len); bp += mask_comp_len;
    }

    bool has_tz = false;
    if (m_act > 0) {
        size_t s1_end = bp;
        has_tz = (tz >= 2) && (best_pred != PRED_DEC);
        if (has_tz) ws.blk_out[bp++] = uint8_t(tz);
        else tz = 0;

        if (best_pred == PRED_D1 || best_pred == PRED_D2) {
            ws.blk_out[bp++] = best_stride;
        } else if (best_pred == PRED_DEC) {
            ws.blk_out[bp++] = best_dec_exp;
            store_u16(ws.blk_out + bp, best_n_exc); bp += 2;
            if (best_n_exc > 0) {
                std::memcpy(ws.blk_out + bp, ws.exc_idx, best_n_exc * sizeof(uint16_t));
                bp += best_n_exc * sizeof(uint16_t);
                std::memcpy(ws.blk_out + bp, ws.exc_raw, best_n_exc * sizeof(UT));
                bp += best_n_exc * sizeof(UT);
            }
        }
        bp += encode_stage3<PT>(z_best, m_act, cfg, ws.blk_out + bp, ws, stats);

        size_t best_s23_len = bp - s1_end;
        const uint8_t* alt_src = nullptr;

        auto beats_margin = [&](size_t cand_len, size_t cur_best, size_t min_abs) noexcept -> bool {
            if (cand_len >= cur_best) return false;
            if (cfg.min_alt_gain_permille == 0) return true;
            size_t req = std::max<size_t>(min_abs, (cur_best * cfg.min_alt_gain_permille) / 1000u);
            return (cur_best - cand_len) >= req;
        };

        if (cfg.enable_dict && m_act >= 64) {
            size_t dict_len = 0;
            if (try_block_dict<PT>(stage2_in, m_act, ws, dict_len, cfg.enable_huf4) && dict_len < best_s23_len) {
                best_pred = PRED_DICT;
                has_tz = false;
                tz = 0;
                best_s23_len = dict_len;
                alt_src = ws.dict_out;
            }
        }

        if (cfg.enable_dict10 && m_act >= 128 && best_pred != PRED_DICT) {
            size_t d10_len = 0;
            if (try_block_dict10<PT>(stage2_in, m_act, ws, d10_len, cfg.enable_huf4,
                                     best_s23_len, cfg.fast_candidate_gates, stats)
                && beats_margin(d10_len, best_s23_len, 16)) {
                best_pred = PRED_DICT10;
                has_tz = false;
                tz = 0;
                best_s23_len = d10_len;
                alt_src = ws.dict10_out;
            }
        }

        if constexpr (sizeof(UT) == 8) {
            if (cfg.enable_f32_narrow && m_act >= 64) {
                size_t f32_len = 0;
                if (try_f32_narrow<PT>(stage2_in, m_act, m, ndims, stream_col_demux, sieve_mode,
                                       td, th, tw, cfg, ws, stats, f32_len) && f32_len < best_s23_len) {
                    best_pred = PRED_F32_NARROW;
                    has_tz = false;
                    tz = 0;
                    best_s23_len = f32_len;
                    alt_src = ws.f32_out;
                }
            }
        }

        if (cfg.enable_bplane && m_act >= 64 && best_s23_len * 10 > m_act * sizeof(UT) * 5) {
            size_t bp_len = 0;
            if (try_bplane_encode<PT>(stage2_in, m_act, ws, cfg.enable_huf4,
                                      best_s23_len, cfg.fast_candidate_gates, stats, bp_len)
                && beats_margin(bp_len, best_s23_len, 16)) {
                best_pred = PRED_BPLANE;
                has_tz = false;
                tz = 0;
                best_s23_len = bp_len;
                alt_src = ws.bp_out;
            }
        }

        if (alt_src != nullptr) {
            std::memcpy(ws.blk_out + s1_end, alt_src, best_s23_len);
            bp = s1_end + best_s23_len;
        }
    }

    uint8_t flags = (uint8_t)((sieve_mode & 3u)
                            | ((best_pred & 15u) << 2)
                            | ((cfg.enable_split_k ? 1u : 0u) << 6)
                            | ((has_tz ? 1u : 0u) << 7));
    ws.blk_out[0] = flags;

    if (bp >= m * sizeof(UT)) {
        ++stats.n_raw;
        dst[0] = BLK_RAW;
        std::memcpy(dst + 1, tile, m * sizeof(UT));
        return 1 + m * sizeof(UT);
    }

    if (has_tz) {
        ++stats.n_tz_blocks;
        stats.tz_bits_sum += uint64_t(tz);
    }
    if (best_pred == PRED_DEC) ++stats.n_dec;
    else if (best_pred == PRED_DICT) ++stats.n_dict;
    else if (best_pred == PRED_BPLANE) ++stats.n_bplane;
    else if (best_pred == PRED_F32_NARROW) ++stats.n_f32_narrow;
    else if (best_pred == PRED_DICT10) ++stats.n_dict10;
    else if (best_pred == PRED_RAW_OU) ++stats.n_raw_ou;
    else if (best_pred == PRED_D1) ++stats.n_d1;
    else if (best_pred == PRED_D2) ++stats.n_d2;
    else if (best_pred == PRED_LOR2D) ++stats.n_lor2d;
    else if (best_pred == PRED_LOR3D) ++stats.n_lor3d;

    dst[0] = BLK_ENCODED;
    std::memcpy(dst + 1, ws.blk_out, bp);
    return 1 + bp;
}

template <typename PT>
inline DecodeStatus decode_tile_core(const uint8_t* __restrict in,
                                     size_t comp_avail,
                                     size_t m,
                                     size_t th,
                                     size_t tw,
                                     size_t td,
                                     uint8_t ndims,
                                     bool stream_bswap,
                                     bool stream_col_demux,
                                     bool allow_v3_modes,
                                     const SieveConfig& cfg,
                                     DecodeWorkspace<PT>& ws,
                                     SieveStats& stats,
                                     size_t& consumed_out) noexcept {
    using UT = typename Trait<PT>::UT;
    using ST = typename Trait<PT>::ST;
    constexpr int W = Trait<PT>::W;
    using Clock = std::chrono::steady_clock;

    consumed_out = 0;
    if (m > BLK_SIZE) return DecodeStatus::CorruptStream;
    if (comp_avail < 1) return DecodeStatus::TruncatedInput;
    size_t pos = 0;
    uint8_t blk_mode = in[pos++];
    if (blk_mode > BLK_ENCODED) return DecodeStatus::CorruptStream;

    UT* tile = ws.tile;
    UT* act = ws.act;
    UT* ou = ws.ou;
    UT* z_buf = ws.z_best;

    if (blk_mode == BLK_CONST) {
        if (comp_avail - pos < sizeof(UT)) return DecodeStatus::TruncatedInput;
        UT v;
        std::memcpy(&v, in + pos, sizeof(UT));
        pos += sizeof(UT);
        for (size_t i = 0; i < m; ++i) tile[i] = v;
        if (stream_bswap) bswap_vec<PT>(tile, m);
        consumed_out = pos;
        return DecodeStatus::Ok;
    }
    if (blk_mode == BLK_RAW) {
        if (comp_avail - pos < m * sizeof(UT)) return DecodeStatus::TruncatedInput;
        std::memcpy(tile, in + pos, m * sizeof(UT));
        pos += m * sizeof(UT);
        if (stream_bswap) bswap_vec<PT>(tile, m);
        consumed_out = pos;
        return DecodeStatus::Ok;
    }

    if (pos >= comp_avail) return DecodeStatus::TruncatedInput;
    uint8_t flags = in[pos++];
    uint8_t sieve_mode = flags & 3u;
    uint8_t pred_mode = (flags >> 2) & 15u;
    bool has_split_hi = ((flags >> 6) & 1u) != 0;
    bool has_tz = ((flags >> 7) & 1u) != 0;

    uint8_t max_pred = allow_v3_modes ? PRED_DICT10 : PRED_DICT;
    if (sieve_mode > SIEVE_REP || pred_mode > max_pred) {
        return DecodeStatus::CorruptStream;
    }
    if (pred_mode == PRED_F32_NARROW && sizeof(UT) != 8) {
        return DecodeStatus::CorruptStream;
    }

    UT v_dom = 0;
    size_t m_act = m;
    if (sieve_mode != SIEVE_NONE) {
        if (sieve_mode == SIEVE_DOM) {
            if (comp_avail - pos < sizeof(UT)) return DecodeStatus::TruncatedInput;
            std::memcpy(&v_dom, in + pos, sizeof(UT));
            pos += sizeof(UT);
        }
        if (comp_avail - pos < 2) return DecodeStatus::TruncatedInput;
        m_act = load_u16(in + pos);
        pos += 2;
        if (m_act > m) return DecodeStatus::CorruptStream;
        auto t0 = cfg.collect_timing ? Clock::now() : Clock::time_point{};
        size_t mask_consumed = 0;
        if (!rans_decompress_u8_safe(in + pos, comp_avail - pos, (m + 7) / 8,
                                     ws.mask_bytes, ws.rscratch, mask_consumed)) {
            return DecodeStatus::CorruptStream;
        }
        pos += mask_consumed;
        size_t pop_cnt = 0;
        size_t n_full_u64 = m >> 6;
        for (size_t wi = 0; wi < n_full_u64; ++wi) {
            uint64_t w;
            std::memcpy(&w, ws.mask_bytes + wi * 8, 8);
            pop_cnt += size_t(__builtin_popcountll(w));
        }
        size_t rem_bits = m & 63u;
        if (rem_bits > 0) {
            size_t byte_off = n_full_u64 * 8;
            size_t rem_bytes = (rem_bits + 7u) >> 3;
            uint64_t w = 0;
            std::memcpy(&w, ws.mask_bytes + byte_off, rem_bytes);
            uint64_t bmask = (uint64_t(1) << rem_bits) - 1ULL;
            pop_cnt += size_t(__builtin_popcountll(w & bmask));
        }
        if (pop_cnt != m_act) return DecodeStatus::CorruptStream;
        if (cfg.collect_timing) stats.t_dec_rans += std::chrono::duration<double>(Clock::now() - t0).count();
    }
    if ((pred_mode == PRED_LOR2D && (m_act != m || td != 1 || th * tw != m)) ||
        (pred_mode == PRED_LOR3D && (m_act != m || td * th * tw != m))) {
        return DecodeStatus::CorruptStream;
    }

    UT* pred_out = (sieve_mode == SIEVE_NONE) ? tile : act;
    if (m_act > 0) {
        if ((pred_mode == PRED_DICT || pred_mode == PRED_BPLANE ||
             pred_mode == PRED_F32_NARROW || pred_mode == PRED_DICT10) && has_tz) {
            return DecodeStatus::CorruptStream;
        }
        uint8_t tz = 0;
        if (has_tz) {
            if (pos >= comp_avail) return DecodeStatus::TruncatedInput;
            tz = in[pos++];
            if (tz >= W) return DecodeStatus::CorruptStream;
        }
        if (pred_mode == PRED_DICT) {
            if (pos >= comp_avail) return DecodeStatus::TruncatedInput;
            int n_unique = int(in[pos++]) + 1;
            if (comp_avail - pos < size_t(n_unique) * sizeof(UT)) return DecodeStatus::TruncatedInput;
            UT dvals[256];
            std::memcpy(dvals, in + pos, size_t(n_unique) * sizeof(UT));
            pos += size_t(n_unique) * sizeof(UT);
            auto t0_r = cfg.collect_timing ? Clock::now() : Clock::time_point{};
            uint8_t* dcodes = ws.bp_planes[0];
            size_t dict_consumed = 0;
            if (!rans_decompress_u8_safe(in + pos, comp_avail - pos, m_act,
                                         dcodes, ws.rscratch, dict_consumed)) {
                return DecodeStatus::CorruptStream;
            }
            pos += dict_consumed;
            if (cfg.collect_timing) stats.t_dec_rans += std::chrono::duration<double>(Clock::now() - t0_r).count();
            auto t0_p = cfg.collect_timing ? Clock::now() : Clock::time_point{};
            for (size_t i = 0; i < m_act; ++i) {
                uint8_t code = dcodes[i];
                if (int(code) >= n_unique) return DecodeStatus::CorruptStream;
                pred_out[i] = dvals[code];
            }
            if (cfg.collect_timing) stats.t_dec_pred += std::chrono::duration<double>(Clock::now() - t0_p).count();
        } else if (pred_mode == PRED_BPLANE) {
            size_t used = 0;
            DecodeStatus st = decode_bplane_safe<PT>(
                in + pos, comp_avail - pos, m_act, pred_out, ws, stats, cfg, used);
            if (st != DecodeStatus::Ok) return st;
            pos += used;
        } else if (pred_mode == PRED_F32_NARROW) {
            size_t used = 0;
            DecodeStatus st = decode_f32_narrow_safe<PT>(
                in + pos, comp_avail - pos, m_act, m, ndims, stream_col_demux,
                td, th, tw, pred_out, ws, stats, cfg, used);
            if (st != DecodeStatus::Ok) return st;
            pos += used;
        } else if (pred_mode == PRED_DICT10) {
            size_t used = 0;
            DecodeStatus st = decode_dict10_safe<PT>(
                in + pos, comp_avail - pos, m_act, pred_out, ws, stats, cfg, used);
            if (st != DecodeStatus::Ok) return st;
            pos += used;
        } else {
            uint8_t stride = 1;
            uint8_t dec_exp = 0;
            uint16_t n_exc = 0;
            const uint8_t* exc_idx_ptr = nullptr;
            const uint8_t* exc_raw_ptr = nullptr;

            if (pred_mode == PRED_D1 || pred_mode == PRED_D2) {
                if (pos >= comp_avail) return DecodeStatus::TruncatedInput;
                stride = in[pos++];
                if (stride == 0) return DecodeStatus::CorruptStream;
            } else if (pred_mode == PRED_DEC) {
                if (comp_avail - pos < 3) return DecodeStatus::TruncatedInput;
                dec_exp = in[pos++];
                if (dec_exp > Trait<PT>::max_dec_exp) return DecodeStatus::CorruptStream;
                n_exc = load_u16(in + pos);
                pos += 2;
                if (size_t(n_exc) > m_act) return DecodeStatus::CorruptStream;
                if (n_exc > 0) {
                    size_t need_exc = size_t(n_exc) * (sizeof(uint16_t) + sizeof(UT));
                    if (comp_avail - pos < need_exc) return DecodeStatus::TruncatedInput;
                    exc_idx_ptr = in + pos;
                    pos += size_t(n_exc) * sizeof(uint16_t);
                    exc_raw_ptr = in + pos;
                    pos += size_t(n_exc) * sizeof(UT);
                    for (uint16_t e = 0; e < n_exc; ++e) {
                        if (load_u16(exc_idx_ptr + e * 2) >= m_act) return DecodeStatus::CorruptStream;
                    }
                }
            }

            size_t s3_consumed = 0;
            DecodeStatus st3 = decode_stage3_safe<PT>(
                in + pos, comp_avail - pos, m_act, has_split_hi, cfg, z_buf, ws, stats, s3_consumed);
            if (st3 != DecodeStatus::Ok) return st3;
            pos += s3_consumed;

            auto t0 = cfg.collect_timing ? Clock::now() : Clock::time_point{};
            if (pred_mode == PRED_DEC) {
                unzigzag_vec<PT>(z_buf, ou, m_act);
                if constexpr (sizeof(UT) == 4) prefix_sum_s1_u32(ou, m_act);
                else prefix_sum_s1_u64(ou, m_act);

                double scale = POW10[dec_exp];
                size_t i = 0;
                if constexpr (sizeof(UT) == 4) {
                    const __m256d vscale = _mm256_set1_pd(scale);
                    for (; i + 8 <= m_act; i += 8) {
                        __m128i qi0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(ou + i));
                        __m128i qi1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(ou + i + 4));
                        __m128 f0 = _mm256_cvtpd_ps(_mm256_div_pd(_mm256_cvtepi32_pd(qi0), vscale));
                        __m128 f1 = _mm256_cvtpd_ps(_mm256_div_pd(_mm256_cvtepi32_pd(qi1), vscale));
                        _mm_storeu_si128(reinterpret_cast<__m128i*>(pred_out + i), _mm_castps_si128(f0));
                        _mm_storeu_si128(reinterpret_cast<__m128i*>(pred_out + i + 4), _mm_castps_si128(f1));
                    }
                } else {
#if defined(__AVX512DQ__) && defined(__AVX512F__)
                    if (cfg.enable_avx512) {
                        const __m512d vscale = _mm512_set1_pd(scale);
                        for (; i + 8 <= m_act; i += 8) {
                            __m512i qi = _mm512_loadu_si512(reinterpret_cast<const void*>(ou + i));
                            __m512d vd = _mm512_div_pd(_mm512_cvtepi64_pd(qi), vscale);
                            _mm512_storeu_pd(reinterpret_cast<double*>(pred_out + i), vd);
                        }
                    }
#endif
                }
                for (; i < m_act; ++i) {
                    ST q_st = (ST)ou[i];
                    PT v = (PT)((double)q_st / scale);
                    std::memcpy(pred_out + i, &v, sizeof(UT));
                }
                for (uint16_t e = 0; e < n_exc; ++e) {
                    uint16_t idx = load_u16(exc_idx_ptr + e * 2);
                    std::memcpy(pred_out + idx, exc_raw_ptr + e * sizeof(UT), sizeof(UT));
                }
            } else {
                if (pred_mode == PRED_RAW_OU) std::memcpy(ou, z_buf, m_act * sizeof(UT));
                else if (pred_mode == PRED_D1) d1_decode<PT>(z_buf, ou, m_act, stride);
                else if (pred_mode == PRED_D2) d2_decode<PT>(z_buf, ou, m_act, stride);
                else if (pred_mode == PRED_LOR2D) lorenzo2d_decode<PT>(z_buf, ou, th, tw);
                else if (pred_mode == PRED_LOR3D) lorenzo3d_decode<PT>(z_buf, ou, td, th, tw);
                if (tz > 0) undo_tz_ordered_vec<PT>(ou, pred_out, m_act, tz);
                else from_ordered_vec<PT>(ou, pred_out, m_act);
            }
            if (cfg.collect_timing) stats.t_dec_pred += std::chrono::duration<double>(Clock::now() - t0).count();
        }
    }

    if (sieve_mode != SIEVE_NONE) {
        auto t0 = cfg.collect_timing ? Clock::now() : Clock::time_point{};
        if (sieve_mode == SIEVE_DOM) expand_sieve_dom<PT>(act, ws.mask_bytes, m, v_dom, tile, cfg.enable_avx512);
        else expand_sieve_rep<PT>(act, ws.mask_bytes, m, tile);
        if (cfg.collect_timing) stats.t_dec_sieve += std::chrono::duration<double>(Clock::now() - t0).count();
    }
    if (stream_bswap) bswap_vec<PT>(tile, m);
    consumed_out = pos;
    return DecodeStatus::Ok;
}

inline DecodeStatus validate_compress_inputs(const void* src,
                                             size_t n_elems,
                                             const std::vector<uint32_t>& dims,
                                             uint8_t& ndims_out,
                                             uint32_t dim_arr_out[3]) noexcept {
    dim_arr_out[0] = 1;
    dim_arr_out[1] = 1;
    dim_arr_out[2] = 1;

    if (n_elems > 0 && src == nullptr) return DecodeStatus::InvalidInput;

    if (n_elems == 0) {
        if (dims.empty()) {
            ndims_out = 1;
            dim_arr_out[0] = 0;
            return DecodeStatus::Ok;
        }
        if (dims.size() > 3) return DecodeStatus::InvalidDims;
        unsigned __int128 prod = 1;
        for (uint32_t d : dims) prod *= d;
        if (prod != 0) return DecodeStatus::InvalidDims;
        ndims_out = uint8_t(dims.size());
        for (size_t d = 0; d < dims.size(); ++d) dim_arr_out[d] = dims[d];
        return DecodeStatus::Ok;
    }

    if (dims.empty() || dims.size() > 3) return DecodeStatus::InvalidDims;
    ndims_out = uint8_t(dims.size());
    for (size_t d = 0; d < dims.size(); ++d) dim_arr_out[d] = dims[d];
    if (ndims_out == 1) {
        if (n_elems <= 0xFFFFFFFFULL && dim_arr_out[0] != n_elems) return DecodeStatus::InvalidDims;
        if (n_elems > 0xFFFFFFFFULL) dim_arr_out[0] = uint32_t(n_elems);
    } else {
        unsigned __int128 prod = 1;
        for (uint8_t d = 0; d < ndims_out; ++d) prod *= dim_arr_out[d];
        if (prod != (unsigned __int128)n_elems) return DecodeStatus::InvalidDims;
    }
    return DecodeStatus::Ok;
}

template <typename PT>
[[gnu::noinline]] inline DecodeStatus compress_impl(const PT* __restrict src,
                                                    size_t n_elems,
                                                    const std::vector<uint32_t>& dims,
                                                    std::vector<uint8_t>& out,
                                                    size_t& out_bytes,
                                                    int num_threads,
                                                    const SieveConfig& cfg,
                                                    SieveStats* stats_out,
                                                    CodecWorkspace<PT>* ext_ws) {
    using UT = typename Trait<PT>::UT;
    out_bytes = 0;

    uint8_t ndims = 1;
    uint32_t dim_arr[3] = {1, 1, 1};
    DecodeStatus vst = validate_compress_inputs(src, n_elems, dims, ndims, dim_arr);
    if (vst != DecodeStatus::Ok) return vst;

    SieveStats local_stats;
    SieveStats& stats = stats_out ? *stats_out : local_stats;
    stats.total_elems += n_elems;

    const UT* raw_src = reinterpret_cast<const UT*>(src);
    bool stream_bswap = (n_elems > 0 && cfg.enable_endian_guard) ? detect_big_endian<PT>(raw_src, n_elems) : false;
    bool stream_col_demux = (n_elems > 0 && cfg.enable_col_demux && ndims == 2 && dim_arr[1] >= 2 && dim_arr[1] <= 32 && dim_arr[0] >= 16 * dim_arr[1]);
    stats.bswap_used = stream_bswap;
    stats.col_demux_used = stream_col_demux;

    size_t hdr_size = 16 + size_t(ndims) * 4;
    auto write_header = [&](uint8_t* p) {
        std::memcpy(p, "SF04", 4);
        p[4] = Trait<PT>::dtype_id;
        p[5] = ndims;
        p[6] = uint8_t((stream_bswap ? 1u : 0u) | (stream_col_demux ? 2u : 0u));
        p[7] = 0;
        store_u64(p + 8, uint64_t(n_elems));
        for (uint8_t d = 0; d < ndims; ++d) store_u32(p + 16 + size_t(d) * 4, dim_arr[d]);
    };

    if (n_elems == 0) {
        size_t tot = hdr_size + 20;
        if (out.size() < tot) out.resize(tot);
        write_header(out.data());
        store_u64(out.data() + hdr_size, uint64_t(hdr_size));
        store_u64(out.data() + hdr_size + 8, 0ULL);
        std::memcpy(out.data() + hdr_size + 16, "S4IX", 4);
        out_bytes = tot;
        return DecodeStatus::Ok;
    }

    std::vector<TileDesc> plan;
    build_tile_plan(ndims, dim_arr, n_elems, stream_col_demux, plan);
    const size_t n_tiles = plan.size();
    const size_t footer_bytes = (n_tiles + 1) * 8 + 12;

    if (num_threads <= 1 || n_tiles <= 1) {
        size_t max_out = hdr_size + n_elems * sizeof(PT) + n_tiles * 64 + footer_bytes;
        if (out.size() < max_out) out.resize(max_out);
        uint8_t* dst = out.data();
        write_header(dst);
        size_t pos = hdr_size;
        std::vector<uint64_t> offsets(n_tiles + 1);
        std::unique_ptr<CodecWorkspace<PT>> owned_ws;
        CodecWorkspace<PT>* ws_ptr = ext_ws;
        if (!ws_ptr) {
            owned_ws = std::make_unique<CodecWorkspace<PT>>();
            ws_ptr = owned_ws.get();
        }
        CodecWorkspace<PT>& ws = *ws_ptr;
        for (size_t t = 0; t < n_tiles; ++t) {
            offsets[t] = uint64_t(pos);
            copy_tile_in<UT>(raw_src, ndims, dim_arr, stream_col_demux, plan[t], ws.tile);
            pos += encode_tile_core<PT>(plan[t].m, plan[t].th, plan[t].tw, plan[t].td,
                                        ndims, stream_bswap, stream_col_demux, cfg, ws, stats, dst + pos);
        }
        offsets[n_tiles] = uint64_t(pos);
        std::memcpy(dst + pos, offsets.data(), (n_tiles + 1) * 8);
        pos += (n_tiles + 1) * 8;
        store_u64(dst + pos, uint64_t(n_tiles)); pos += 8;
        std::memcpy(dst + pos, "S4IX", 4); pos += 4;
        stats.avg_tz_bits = stats.n_blocks ? (double(stats.tz_bits_sum) / double(stats.n_blocks)) : 0.0;
        out_bytes = pos;
        return DecodeStatus::Ok;
    }

    std::vector<std::vector<uint8_t>> blobs(n_tiles);
#ifdef _OPENMP
    int nt = (int)std::min<size_t>(size_t(num_threads), n_tiles);
#pragma omp parallel num_threads(nt)
#endif
    {
        ScopedCanonicalFPEnv fp_guard;
        auto ws_ptr = std::make_unique<CodecWorkspace<PT>>();
        CodecWorkspace<PT>& ws = *ws_ptr;
        std::vector<uint8_t> tbuf(BLK_SIZE * sizeof(UT) + 4096);
        SieveStats t_stats;

#ifdef _OPENMP
#pragma omp for schedule(dynamic, 4)
#endif
        for (ptrdiff_t ti = 0; ti < (ptrdiff_t)n_tiles; ++ti) {
            size_t t = (size_t)ti;
            copy_tile_in<UT>(raw_src, ndims, dim_arr, stream_col_demux, plan[t], ws.tile);
            size_t tlen = encode_tile_core<PT>(plan[t].m, plan[t].th, plan[t].tw, plan[t].td,
                                               ndims, stream_bswap, stream_col_demux, cfg, ws, t_stats, tbuf.data());
            blobs[t].assign(tbuf.data(), tbuf.data() + tlen);
        }

#ifdef _OPENMP
#pragma omp critical
#endif
        {
            merge_stats(stats, t_stats);
        }
    }

    std::vector<uint64_t> offsets(n_tiles + 1);
    size_t pos = hdr_size;
    for (size_t t = 0; t < n_tiles; ++t) {
        offsets[t] = uint64_t(pos);
        pos += blobs[t].size();
    }
    offsets[n_tiles] = uint64_t(pos);
    size_t total_bytes = pos + footer_bytes;
    if (out.size() < total_bytes) out.resize(total_bytes);

    uint8_t* dst = out.data();
    write_header(dst);
#ifdef _OPENMP
#pragma omp parallel for schedule(static) num_threads(nt) if (n_tiles >= 64)
#endif
    for (ptrdiff_t ti = 0; ti < (ptrdiff_t)n_tiles; ++ti) {
        size_t t = (size_t)ti;
        std::memcpy(dst + offsets[t], blobs[t].data(), blobs[t].size());
    }
    std::memcpy(dst + pos, offsets.data(), (n_tiles + 1) * 8);
    pos += (n_tiles + 1) * 8;
    store_u64(dst + pos, uint64_t(n_tiles)); pos += 8;
    std::memcpy(dst + pos, "S4IX", 4); pos += 4;
    stats.avg_tz_bits = stats.n_blocks ? (double(stats.tz_bits_sum) / double(stats.n_blocks)) : 0.0;
    out_bytes = pos;
    return DecodeStatus::Ok;
}

template <typename PT>
[[gnu::noinline]] inline DecodeStatus decompress_sf04_from_index(const uint8_t* __restrict comp,
                                                                 const Sf04Index& idx,
                                                                 PT* __restrict dst_pt,
                                                                 size_t dst_cap_elems,
                                                                 int num_threads,
                                                                 const SieveConfig& cfg,
                                                                 SieveStats& stats,
                                                                 size_t& out_elems,
                                                                 DecodeWorkspace<PT>* ext_ws) noexcept {
    using UT = typename Trait<PT>::UT;
    out_elems = 0;
    if (idx.n_elems > dst_cap_elems) return DecodeStatus::OutputTooSmall;
    if (idx.n_elems == 0) { out_elems = 0; return DecodeStatus::Ok; }
    if (dst_pt == nullptr) return DecodeStatus::OutputTooSmall;

    std::vector<TileDesc> plan;
    try {
        build_tile_plan(idx.ndims, idx.dims, idx.n_elems, idx.stream_col_demux, plan);
    } catch (...) {
        return DecodeStatus::CorruptStream;
    }
    if (plan.size() != idx.n_tiles) return DecodeStatus::CorruptStream;

    UT* raw_dst = reinterpret_cast<UT*>(dst_pt);
    if (num_threads <= 1 || idx.n_tiles <= 1) {
        std::unique_ptr<DecodeWorkspace<PT>> owned_ws;
        DecodeWorkspace<PT>* ws_ptr = ext_ws;
        if (!ws_ptr) {
            owned_ws.reset(new (std::nothrow) DecodeWorkspace<PT>());
            ws_ptr = owned_ws.get();
            if (!ws_ptr) return DecodeStatus::CorruptStream;
        }
        DecodeWorkspace<PT>& ws = *ws_ptr;
        for (size_t t = 0; t < idx.n_tiles; ++t) {
            uint64_t tb = idx.tile_begin(t), te = idx.tile_end(t);
            size_t used = 0;
            DecodeStatus td_st = decode_tile_core<PT>(
                comp + tb, size_t(te - tb), plan[t].m, plan[t].th, plan[t].tw, plan[t].td,
                idx.ndims, idx.stream_bswap, idx.stream_col_demux, true, cfg, ws, stats, used);
            if (td_st != DecodeStatus::Ok) return td_st;
            if (used != size_t(te - tb)) return DecodeStatus::CorruptStream;
            copy_tile_out<UT>(ws.tile, idx.ndims, idx.dims, idx.stream_col_demux, plan[t], raw_dst);
        }
        out_elems = idx.n_elems;
        return DecodeStatus::Ok;
    }

    std::atomic<uint8_t> first_err{0};
    auto record_err = [&](DecodeStatus e) noexcept {
        uint8_t expected = 0;
        first_err.compare_exchange_strong(expected, uint8_t(e), std::memory_order_relaxed);
    };

#ifdef _OPENMP
    int nt = (int)std::min<size_t>(size_t(num_threads), idx.n_tiles);
#pragma omp parallel num_threads(nt)
#endif
    {
        ScopedCanonicalFPEnv fp_guard;
        std::unique_ptr<DecodeWorkspace<PT>> ws_ptr(new (std::nothrow) DecodeWorkspace<PT>());
        if (!ws_ptr) {
            record_err(DecodeStatus::CorruptStream);
        } else {
            DecodeWorkspace<PT>& ws = *ws_ptr;
            SieveStats t_stats;

            if (idx.ndims == 2 && idx.stream_col_demux) {
                size_t nx = idx.dims[1];
                size_t n_rb = idx.n_tiles / nx;
#ifdef _OPENMP
#pragma omp for schedule(dynamic, 1)
#endif
                for (ptrdiff_t rbi = 0; rbi < (ptrdiff_t)n_rb; ++rbi) {
                    if (first_err.load(std::memory_order_relaxed) != 0) continue;
                    size_t rb = (size_t)rbi;
                    for (size_t col = 0; col < nx; ++col) {
                        size_t t = rb * nx + col;
                        uint64_t tb = idx.tile_begin(t), te = idx.tile_end(t);
                        size_t used = 0;
                        DecodeStatus td_st = decode_tile_core<PT>(
                            comp + tb, size_t(te - tb), plan[t].m, plan[t].th, plan[t].tw, plan[t].td,
                            idx.ndims, idx.stream_bswap, true, true, cfg, ws, t_stats, used);
                        if (td_st != DecodeStatus::Ok) { record_err(td_st); break; }
                        if (used != size_t(te - tb)) { record_err(DecodeStatus::CorruptStream); break; }
                        copy_tile_out<UT>(ws.tile, idx.ndims, idx.dims, true, plan[t], raw_dst);
                    }
                }
            } else {
#ifdef _OPENMP
#pragma omp for schedule(dynamic, 4)
#endif
                for (ptrdiff_t ti = 0; ti < (ptrdiff_t)idx.n_tiles; ++ti) {
                    if (first_err.load(std::memory_order_relaxed) != 0) continue;
                    size_t t = (size_t)ti;
                    uint64_t tb = idx.tile_begin(t), te = idx.tile_end(t);
                    size_t used = 0;
                    DecodeStatus td_st = decode_tile_core<PT>(
                        comp + tb, size_t(te - tb), plan[t].m, plan[t].th, plan[t].tw, plan[t].td,
                        idx.ndims, idx.stream_bswap, false, true, cfg, ws, t_stats, used);
                    if (td_st != DecodeStatus::Ok) { record_err(td_st); continue; }
                    if (used != size_t(te - tb)) { record_err(DecodeStatus::CorruptStream); continue; }
                    copy_tile_out<UT>(ws.tile, idx.ndims, idx.dims, false, plan[t], raw_dst);
                }
            }

#ifdef _OPENMP
#pragma omp critical
#endif
            {
                merge_stats(stats, t_stats);
            }
        }
    }

    uint8_t err = first_err.load(std::memory_order_relaxed);
    if (err != 0) return DecodeStatus(err);
    out_elems = idx.n_elems;
    return DecodeStatus::Ok;
}

template <typename PT>
[[gnu::noinline]] inline DecodeStatus decompress_impl(const uint8_t* __restrict comp,
                                                     size_t comp_bytes,
                                                     PT* __restrict dst_pt,
                                                     size_t dst_cap_elems,
                                                     int num_threads,
                                                     const SieveConfig& cfg,
                                                     SieveStats& stats,
                                                     size_t& out_elems,
                                                     DecodeWorkspace<PT>* ext_ws) noexcept {
    using UT = typename Trait<PT>::UT;
    out_elems = 0;
    if (comp == nullptr || comp_bytes < 16) return DecodeStatus::TruncatedInput;

    bool is_v4 = (std::memcmp(comp, "SF04", 4) == 0);
    bool is_v3 = (std::memcmp(comp, "SF03", 4) == 0);
    bool is_v2 = (std::memcmp(comp, "SF02", 4) == 0);
    if (!is_v4 && !is_v3 && !is_v2) return DecodeStatus::InvalidMagic;

    if (is_v4) {
        Sf04Index idx;
        DecodeStatus st = parse_sf04_index<PT>(comp, comp_bytes, idx);
        if (st != DecodeStatus::Ok) return st;
        return decompress_sf04_from_index<PT>(comp, idx, dst_pt, dst_cap_elems, num_threads, cfg, stats, out_elems, ext_ws);
    }

    // Legacy SF02 / SF03 sequential decode path (bounded by comp_bytes)
    uint8_t dtype = comp[4];
    if (dtype != Trait<PT>::dtype_id) return DecodeStatus::DtypeMismatch;
    uint8_t ndims = comp[5];
    if (ndims < 1 || ndims > 3) return DecodeStatus::InvalidDims;
    uint8_t stream_flags = is_v2 ? 0 : comp[6];
    const bool stream_bswap = (stream_flags & 1u) != 0;
    const bool stream_col_demux = (stream_flags & 2u) != 0;
    if (stream_col_demux && ndims != 2) return DecodeStatus::InvalidDims;

    size_t hdr_size = 16 + size_t(ndims) * 4;
    if (comp_bytes < hdr_size) return DecodeStatus::TruncatedInput;
    uint64_t raw_nelems = load_u64(comp + 8);
    if (raw_nelems > std::numeric_limits<size_t>::max()) return DecodeStatus::InvalidDims;
    size_t n_elems = size_t(raw_nelems);

    uint32_t dims[3] = {1, 1, 1};
    for (uint8_t d = 0; d < ndims; ++d) dims[d] = load_u32(comp + 16 + size_t(d) * 4);
    if (ndims == 1) {
        if (n_elems <= 0xFFFFFFFFULL && dims[0] != n_elems) return DecodeStatus::InvalidDims;
    } else {
        unsigned __int128 prod = 1;
        for (uint8_t d = 0; d < ndims; ++d) prod *= dims[d];
        if (prod != (unsigned __int128)n_elems) return DecodeStatus::InvalidDims;
    }
    if (n_elems > dst_cap_elems) return DecodeStatus::OutputTooSmall;
    if (n_elems == 0) { out_elems = 0; return DecodeStatus::Ok; }
    if (dst_pt == nullptr) return DecodeStatus::OutputTooSmall;

    size_t exp_legacy_tiles = 0;
    if (ndims == 1) {
        exp_legacy_tiles = ceil_div_pos(n_elems, BLK_SIZE);
    } else if (ndims == 2) {
        size_t ny = dims[0], nx = dims[1];
        if (stream_col_demux) {
            exp_legacy_tiles = ceil_div_pos(ny, BLK_SIZE) * nx;
        } else {
            size_t tw = std::min<size_t>(128, nx);
            size_t th = std::max<size_t>(1, BLK_SIZE / std::max<size_t>(1, tw));
            exp_legacy_tiles = ceil_div_pos(ny, th) * ceil_div_pos(nx, tw);
        }
    } else {
        exp_legacy_tiles = ceil_div_pos(dims[0], 32) * ceil_div_pos(dims[1], 16) * ceil_div_pos(dims[2], 16);
    }
    if (exp_legacy_tiles > comp_bytes - hdr_size) return DecodeStatus::TruncatedInput;

    std::vector<TileDesc> plan;
    try {
        build_tile_plan(ndims, dims, n_elems, stream_col_demux, plan);
    } catch (...) {
        return DecodeStatus::CorruptStream;
    }
    size_t pos = hdr_size;
    std::unique_ptr<DecodeWorkspace<PT>> owned_ws;
    DecodeWorkspace<PT>* ws_ptr = ext_ws;
    if (!ws_ptr) {
        owned_ws.reset(new (std::nothrow) DecodeWorkspace<PT>());
        ws_ptr = owned_ws.get();
        if (!ws_ptr) return DecodeStatus::CorruptStream;
    }
    DecodeWorkspace<PT>& ws = *ws_ptr;
    UT* raw_dst = reinterpret_cast<UT*>(dst_pt);
    for (size_t t = 0; t < plan.size(); ++t) {
        size_t used = 0;
        DecodeStatus st = decode_tile_core<PT>(
            comp + pos, comp_bytes - pos, plan[t].m, plan[t].th, plan[t].tw, plan[t].td,
            ndims, stream_bswap, stream_col_demux, false, cfg, ws, stats, used);
        if (st != DecodeStatus::Ok) return st;
        pos += used;
        copy_tile_out<UT>(ws.tile, ndims, dims, stream_col_demux, plan[t], raw_dst);
    }
    out_elems = n_elems;
    return DecodeStatus::Ok;
}

// Closed-form exact minimal tx intervals for a row-band [y0, y0+th-1] intersecting [loc_start, loc_end)
// inside a 2D [ny, nx] slice tiled by tw_step. Produces 0, 1, or 2 disjoint inclusive intervals.
inline size_t minimal_tx_intervals_2d(size_t y0,
                                      size_t th,
                                      size_t nx,
                                      size_t tw_step,
                                      size_t nx_tiles,
                                      size_t loc_start,
                                      size_t loc_end,
                                      size_t iv_lo[2],
                                      size_t iv_hi[2]) noexcept {
    if (loc_start >= loc_end) return 0;
    size_t ys = loc_start / nx;
    size_t ye = (loc_end - 1) / nx;
    size_t y1 = y0 + th - 1;
    if (ye < y0 || ys > y1) return 0;

    size_t ry0 = std::max(y0, ys);
    size_t ry1 = std::min(y1, ye);
    if (ry0 == ry1) {
        size_t c_lo = (ry0 == ys) ? (loc_start % nx) : 0;
        size_t c_hi = (ry0 == ye) ? ((loc_end - 1) % nx) : (nx - 1);
        iv_lo[0] = c_lo / tw_step;
        iv_hi[0] = c_hi / tw_step;
        return 1;
    }
    if (ry0 == ys && ry1 == ye && ye == ys + 1) {
        size_t tx_tail = (loc_start % nx) / tw_step;
        size_t tx_head = ((loc_end - 1) % nx) / tw_step;
        if (tx_head + 1 >= tx_tail) {
            iv_lo[0] = 0;
            iv_hi[0] = nx_tiles - 1;
            return 1;
        }
        iv_lo[0] = 0;
        iv_hi[0] = tx_head;
        iv_lo[1] = tx_tail;
        iv_hi[1] = nx_tiles - 1;
        return 2;
    }
    iv_lo[0] = 0;
    iv_hi[0] = nx_tiles - 1;
    return 1;
}

// True O(1)-per-tile range decode against an already-validated Sf04Index.
// Zero footer scanning and zero heap allocation when caller provides DecodeWorkspace<PT>.
template <typename PT>
[[gnu::noinline]] inline DecodeStatus read_range_from_index(const uint8_t* __restrict comp,
                                                            const Sf04Index& idx,
                                                            size_t start_elem,
                                                            size_t count_elems,
                                                            PT* __restrict dst_pt,
                                                            size_t dst_cap_elems,
                                                            DecodeWorkspace<PT>& ws,
                                                            const SieveConfig& cfg,
                                                            RangeStats* stats_out) noexcept {
    using UT = typename Trait<PT>::UT;
    if (stats_out) *stats_out = RangeStats{};

    if (start_elem > idx.n_elems || count_elems > idx.n_elems - start_elem) {
        return DecodeStatus::InvalidDims;
    }
    if (count_elems > dst_cap_elems) return DecodeStatus::OutputTooSmall;
    if (count_elems == 0) return DecodeStatus::Ok;
    if (dst_pt == nullptr) return DecodeStatus::OutputTooSmall;

    const size_t end_elem = start_elem + count_elems;
    UT* raw_dst = reinterpret_cast<UT*>(dst_pt);
    SieveStats dummy_stats;
    size_t total_tile_bytes = 0;
    size_t n_tiles_decoded = 0;

    auto run_tile = [&](size_t t, size_t m, size_t th, size_t tw, size_t td) noexcept -> DecodeStatus {
        if (t >= idx.n_tiles) return DecodeStatus::CorruptStream;
        uint64_t tb = idx.tile_begin(t), te = idx.tile_end(t);
        size_t tbytes = size_t(te - tb);
        size_t used = 0;
        DecodeStatus td_st = decode_tile_core<PT>(
            comp + tb, tbytes, m, th, tw, td,
            idx.ndims, idx.stream_bswap, idx.stream_col_demux, true, cfg, ws, dummy_stats, used);
        if (td_st != DecodeStatus::Ok) return td_st;
        if (used != tbytes) return DecodeStatus::CorruptStream;
        total_tile_bytes += tbytes;
        ++n_tiles_decoded;
        return DecodeStatus::Ok;
    };

    if (idx.ndims == 1) {
        size_t t0 = start_elem / BLK_SIZE;
        size_t t1 = (end_elem - 1) / BLK_SIZE;
        for (size_t t = t0; t <= t1; ++t) {
            size_t tile_off = t * BLK_SIZE;
            size_t m = std::min(BLK_SIZE, idx.n_elems - tile_off);
            DecodeStatus td_st = run_tile(t, m, 1, m, 1);
            if (td_st != DecodeStatus::Ok) return td_st;
            size_t a = std::max(start_elem, tile_off);
            size_t b = std::min(end_elem, tile_off + m);
            std::memcpy(raw_dst + (a - start_elem), ws.tile + (a - tile_off), (b - a) * sizeof(UT));
        }
    } else if (idx.ndims == 2) {
        size_t ny = idx.dims[0], nx = idx.dims[1];
        size_t y_start = start_elem / nx;
        size_t y_end = (end_elem - 1) / nx;
        if (idx.stream_col_demux) {
            size_t rb0 = y_start / BLK_SIZE;
            size_t rb1 = y_end / BLK_SIZE;
            for (size_t rb = rb0; rb <= rb1; ++rb) {
                size_t rb_y0 = rb * BLK_SIZE;
                size_t len = std::min<size_t>(BLK_SIZE, ny - rb_y0);
                for (size_t col = 0; col < nx; ++col) {
                    size_t r_min = (start_elem <= col) ? 0 : ((start_elem - col - 1) / nx + 1);
                    size_t r_max_excl = (end_elem <= col) ? 0 : ((end_elem - 1 - col) / nx + 1);
                    size_t r_lo = std::max(r_min, rb_y0);
                    size_t r_hi = std::min(r_max_excl, rb_y0 + len);
                    if (r_lo >= r_hi) continue;
                    size_t t = rb * nx + col;
                    DecodeStatus td_st = run_tile(t, len, len, 1, 1);
                    if (td_st != DecodeStatus::Ok) return td_st;
                    for (size_t r = r_lo; r < r_hi; ++r) {
                        raw_dst[(r * nx + col) - start_elem] = ws.tile[r - rb_y0];
                    }
                }
            }
        } else {
            size_t tw_step = std::min<size_t>(128, nx);
            size_t th_step = std::max<size_t>(1, BLK_SIZE / std::max<size_t>(1, tw_step));
            size_t nx_tiles = ceil_div_pos(nx, tw_step);
            size_t ty0 = y_start / th_step;
            size_t ty1 = y_end / th_step;
            for (size_t ty = ty0; ty <= ty1; ++ty) {
                size_t y0 = ty * th_step;
                size_t th = std::min(th_step, ny - y0);
                size_t iv_lo[2], iv_hi[2];
                size_t n_iv = minimal_tx_intervals_2d(y0, th, nx, tw_step, nx_tiles, start_elem, end_elem, iv_lo, iv_hi);
                for (size_t k = 0; k < n_iv; ++k) {
                    for (size_t tx = iv_lo[k]; tx <= iv_hi[k]; ++tx) {
                        size_t x0 = tx * tw_step;
                        size_t tw = std::min(tw_step, nx - x0);
                        size_t t = ty * nx_tiles + tx;
                        DecodeStatus td_st = run_tile(t, th * tw, th, tw, 1);
                        if (td_st != DecodeStatus::Ok) return td_st;
                        size_t ry0 = std::max(y0, y_start);
                        size_t ry1 = std::min(y0 + th - 1, y_end);
                        for (size_t y = ry0 - y0; y <= ry1 - y0; ++y) {
                            size_t row_base = (y0 + y) * nx + x0;
                            size_t a = std::max(start_elem, row_base);
                            size_t b = std::min(end_elem, row_base + tw);
                            if (a < b) {
                                std::memcpy(raw_dst + (a - start_elem), ws.tile + y * tw + (a - row_base), (b - a) * sizeof(UT));
                            }
                        }
                    }
                }
            }
        }
    } else {
        size_t nz = idx.dims[0], ny = idx.dims[1], nx = idx.dims[2];
        size_t stride_z = ny * nx;
        size_t ny_tiles = ceil_div_pos(ny, 16);
        size_t nx_tiles = ceil_div_pos(nx, 16);
        size_t z_start = start_elem / stride_z;
        size_t z_end = (end_elem - 1) / stride_z;
        size_t tz0 = z_start / 32;
        size_t tz1 = z_end / 32;

        auto process_3d_tile = [&](size_t tz, size_t z0, size_t td,
                                   size_t ty, size_t y0, size_t th,
                                   size_t tx, size_t rz0, size_t rz1) noexcept -> DecodeStatus {
            size_t x0 = tx * 16;
            size_t tw = std::min<size_t>(16, nx - x0);
            size_t t = (tz * ny_tiles + ty) * nx_tiles + tx;
            DecodeStatus td_st = run_tile(t, td * th * tw, th, tw, td);
            if (td_st != DecodeStatus::Ok) return td_st;
            for (size_t zz = rz0 - z0; zz <= rz1 - z0; ++zz) {
                for (size_t y = 0; y < th; ++y) {
                    size_t rb = ((z0 + zz) * ny + (y0 + y)) * nx + x0;
                    size_t a = std::max(start_elem, rb);
                    size_t b = std::min(end_elem, rb + tw);
                    if (a < b) {
                        std::memcpy(raw_dst + (a - start_elem),
                                    ws.tile + (zz * th + y) * tw + (a - rb),
                                    (b - a) * sizeof(UT));
                    }
                }
            }
            return DecodeStatus::Ok;
        };

        for (size_t tz = tz0; tz <= tz1; ++tz) {
            size_t z0 = tz * 32;
            size_t td = std::min<size_t>(32, nz - z0);
            size_t z1 = z0 + td - 1;
            size_t rz0 = std::max(z0, z_start);
            size_t rz1 = std::min(z1, z_end);

            if (rz0 == rz1) {
                size_t loc_s = (rz0 == z_start) ? (start_elem % stride_z) : 0;
                size_t loc_e = (rz0 == z_end) ? (((end_elem - 1) % stride_z) + 1) : stride_z;
                size_t ty_lo = (loc_s / nx) / 16;
                size_t ty_hi = ((loc_e - 1) / nx) / 16;
                for (size_t ty = ty_lo; ty <= ty_hi; ++ty) {
                    size_t y0 = ty * 16;
                    size_t th = std::min<size_t>(16, ny - y0);
                    size_t iv_lo[2], iv_hi[2];
                    size_t n_iv = minimal_tx_intervals_2d(y0, th, nx, 16, nx_tiles, loc_s, loc_e, iv_lo, iv_hi);
                    for (size_t k = 0; k < n_iv; ++k) {
                        for (size_t tx = iv_lo[k]; tx <= iv_hi[k]; ++tx) {
                            DecodeStatus st = process_3d_tile(tz, z0, td, ty, y0, th, tx, rz0, rz1);
                            if (st != DecodeStatus::Ok) return st;
                        }
                    }
                }
            } else if (rz0 == z_start && rz1 == z_end && z_end == z_start + 1) {
                // Two consecutive z-slices inside this tz slab:
                // slice z_start covers [s0, stride_z) (suffix), slice z_end covers [0, e1) (prefix)
                size_t s0 = start_elem % stride_z;
                size_t e1 = ((end_elem - 1) % stride_z) + 1;
                size_t ty_tail = (s0 / nx) / 16;
                size_t ty_head = ((e1 - 1) / nx) / 16;
                size_t ty_iv_lo[2], ty_iv_hi[2];
                size_t n_ty_iv = 0;
                if (ty_head + 1 >= ty_tail) {
                    ty_iv_lo[0] = 0;
                    ty_iv_hi[0] = ny_tiles - 1;
                    n_ty_iv = 1;
                } else {
                    ty_iv_lo[0] = 0;
                    ty_iv_hi[0] = ty_head;
                    ty_iv_lo[1] = ty_tail;
                    ty_iv_hi[1] = ny_tiles - 1;
                    n_ty_iv = 2;
                }
                for (size_t tk = 0; tk < n_ty_iv; ++tk) {
                    for (size_t ty = ty_iv_lo[tk]; ty <= ty_iv_hi[tk]; ++ty) {
                        size_t y0 = ty * 16;
                        size_t th = std::min<size_t>(16, ny - y0);
                        // Union of prefix from slice z_end [0, e1) and suffix from slice z_start [s0, stride_z)
                        size_t a_lo[2], a_hi[2], b_lo[2], b_hi[2];
                        size_t na = minimal_tx_intervals_2d(y0, th, nx, 16, nx_tiles, 0, e1, a_lo, a_hi);
                        size_t nb = minimal_tx_intervals_2d(y0, th, nx, 16, nx_tiles, s0, stride_z, b_lo, b_hi);
                        size_t iv_lo[2], iv_hi[2];
                        size_t n_iv = 0;
                        if (na == 0 && nb == 0) {
                            continue;
                        } else if (na == 0) {
                            for (size_t k = 0; k < nb; ++k) { iv_lo[k] = b_lo[k]; iv_hi[k] = b_hi[k]; }
                            n_iv = nb;
                        } else if (nb == 0) {
                            for (size_t k = 0; k < na; ++k) { iv_lo[k] = a_lo[k]; iv_hi[k] = a_hi[k]; }
                            n_iv = na;
                        } else {
                            // na == 1 (prefix [0, a_hi[0]]) and nb == 1 (suffix [b_lo[0], nx_tiles-1])
                            if (a_hi[0] + 1 >= b_lo[0]) {
                                iv_lo[0] = 0;
                                iv_hi[0] = nx_tiles - 1;
                                n_iv = 1;
                            } else {
                                iv_lo[0] = 0;
                                iv_hi[0] = a_hi[0];
                                iv_lo[1] = b_lo[0];
                                iv_hi[1] = nx_tiles - 1;
                                n_iv = 2;
                            }
                        }
                        for (size_t k = 0; k < n_iv; ++k) {
                            for (size_t tx = iv_lo[k]; tx <= iv_hi[k]; ++tx) {
                                DecodeStatus st = process_3d_tile(tz, z0, td, ty, y0, th, tx, rz0, rz1);
                                if (st != DecodeStatus::Ok) return st;
                            }
                        }
                    }
                }
            } else {
                // At least one complete z-slice lies inside this tz slab
                for (size_t ty = 0; ty < ny_tiles; ++ty) {
                    size_t y0 = ty * 16;
                    size_t th = std::min<size_t>(16, ny - y0);
                    for (size_t tx = 0; tx < nx_tiles; ++tx) {
                        DecodeStatus st = process_3d_tile(tz, z0, td, ty, y0, th, tx, rz0, rz1);
                        if (st != DecodeStatus::Ok) return st;
                    }
                }
            }
        }
    }

    if (stats_out) {
        stats_out->tile_payload_bytes = total_tile_bytes;
        stats_out->n_tiles_decoded = n_tiles_decoded;
        stats_out->metadata_bytes_touched = n_tiles_decoded * 16u; // two u64 offset entries per tile lookup
    }
    return DecodeStatus::Ok;
}

} // namespace detail

// Reusable per-thread decode context (~389 KB for double, ~229 KB for float).
// Allocated lazily once; zero per-query heap allocation when reused.
template <typename PT>
class DecodeContext {
public:
    DecodeContext() = default;
    DecodeContext(DecodeContext&&) noexcept = default;
    DecodeContext& operator=(DecodeContext&&) noexcept = default;
    DecodeContext(const DecodeContext&) = delete;
    DecodeContext& operator=(const DecodeContext&) = delete;

    detail::DecodeWorkspace<PT>* ensure() noexcept {
        if (!ws_) ws_.reset(new (std::nothrow) detail::DecodeWorkspace<PT>());
        return ws_.get();
    }

    static constexpr size_t workspace_bytes() noexcept {
        return sizeof(detail::DecodeWorkspace<PT>);
    }

private:
    std::unique_ptr<detail::DecodeWorkspace<PT>> ws_;
};

// Reusable per-thread encode context.
template <typename PT>
class EncodeContext {
public:
    EncodeContext() = default;
    EncodeContext(EncodeContext&&) noexcept = default;
    EncodeContext& operator=(EncodeContext&&) noexcept = default;
    EncodeContext(const EncodeContext&) = delete;
    EncodeContext& operator=(const EncodeContext&) = delete;

    detail::CodecWorkspace<PT>* ensure() noexcept {
        if (!ws_) ws_.reset(new (std::nothrow) detail::CodecWorkspace<PT>());
        return ws_.get();
    }

    static constexpr size_t workspace_bytes() noexcept {
        return sizeof(detail::CodecWorkspace<PT>);
    }

private:
    std::unique_ptr<detail::CodecWorkspace<PT>> ws_;
};

// Validated immutable SF04 frame handle.
// Complexity: open() performs one-time Theta(T) header/footer/offset validation;
// subsequent read_range() calls perform O(1) per-tile offset lookup with zero heap allocations
// when paired with a reusable DecodeContext<PT>.
// Lifetime contract: the caller-owned compressed buffer [comp, comp + comp_bytes) must remain
// immutable and valid for the lifetime of this reader (or until close()).
template <typename PT>
class Sf04Reader {
public:
    Sf04Reader() = default;

    DecodeStatus open(const uint8_t* comp, size_t comp_bytes) noexcept {
        close();
        detail::Sf04Index parsed;
        DecodeStatus st = detail::parse_sf04_index<PT>(comp, comp_bytes, parsed);
        if (st != DecodeStatus::Ok) return st;
        comp_ = comp;
        comp_bytes_ = comp_bytes;
        idx_ = parsed;
        open_ = true;
        return DecodeStatus::Ok;
    }

    void close() noexcept {
        comp_ = nullptr;
        comp_bytes_ = 0;
        idx_ = detail::Sf04Index{};
        open_ = false;
    }

    bool is_open() const noexcept { return open_; }
    size_t n_elems() const noexcept { return open_ ? idx_.n_elems : 0; }
    size_t n_tiles() const noexcept { return open_ ? idx_.n_tiles : 0; }
    uint8_t ndims() const noexcept { return open_ ? idx_.ndims : 0; }
    uint32_t dim(uint8_t d) const noexcept { return (open_ && d < idx_.ndims) ? idx_.dims[d] : 0; }
    size_t header_bytes() const noexcept { return open_ ? idx_.hdr_size : 0; }
    size_t footer_bytes() const noexcept { return open_ ? (comp_bytes_ - idx_.footer_start) : 0; }
    size_t compressed_bytes() const noexcept { return comp_bytes_; }
    size_t tile_bytes(size_t t) const noexcept {
        if (!open_ || t >= idx_.n_tiles) return 0;
        return size_t(idx_.tile_end(t) - idx_.tile_begin(t));
    }

    DecodeStatus read_range(size_t start_elem,
                            size_t count_elems,
                            PT* __restrict dst_pt,
                            size_t dst_cap_elems,
                            DecodeContext<PT>& ctx,
                            const SieveConfig& cfg = SieveConfig{},
                            RangeStats* stats_out = nullptr) const noexcept {
        if (stats_out) *stats_out = RangeStats{};
        if (!open_) return DecodeStatus::InvalidInput;
        detail::ScopedCanonicalFPEnv fp_guard;
        detail::DecodeWorkspace<PT>* ws = ctx.ensure();
        if (!ws) return DecodeStatus::CorruptStream;
        return detail::read_range_from_index<PT>(
            comp_, idx_, start_elem, count_elems, dst_pt, dst_cap_elems, *ws, cfg, stats_out);
    }

    DecodeStatus read_full(PT* __restrict dst_pt,
                           size_t dst_cap_elems,
                           size_t& out_elems,
                           DecodeContext<PT>& ctx,
                           const SieveConfig& cfg = SieveConfig{},
                           SieveStats* stats_out = nullptr) const noexcept {
        out_elems = 0;
        if (!open_) return DecodeStatus::InvalidInput;
        detail::ScopedCanonicalFPEnv fp_guard;
        SieveStats local_stats;
        SieveStats& stats = stats_out ? *stats_out : local_stats;
        detail::DecodeWorkspace<PT>* ws = ctx.ensure();
        if (!ws) return DecodeStatus::CorruptStream;
        return detail::decompress_sf04_from_index<PT>(
            comp_, idx_, dst_pt, dst_cap_elems, 1, cfg, stats, out_elems, ws);
    }

    DecodeStatus read_full_parallel(PT* __restrict dst_pt,
                                    size_t dst_cap_elems,
                                    size_t& out_elems,
                                    int num_threads,
                                    const SieveConfig& cfg = SieveConfig{},
                                    SieveStats* stats_out = nullptr) const noexcept {
        out_elems = 0;
        if (!open_) return DecodeStatus::InvalidInput;
        detail::ScopedCanonicalFPEnv fp_guard;
        SieveStats local_stats;
        SieveStats& stats = stats_out ? *stats_out : local_stats;
        return detail::decompress_sf04_from_index<PT>(
            comp_, idx_, dst_pt, dst_cap_elems, num_threads, cfg, stats, out_elems, nullptr);
    }

private:
    const uint8_t* comp_ = nullptr;
    size_t comp_bytes_ = 0;
    detail::Sf04Index idx_{};
    bool open_ = false;
};

template <typename PT>
inline DecodeStatus compress_parallel_checked(const PT* __restrict src,
                                              size_t n_elems,
                                              const std::vector<uint32_t>& dims,
                                              std::vector<uint8_t>& out,
                                              size_t& out_bytes,
                                              int num_threads,
                                              const SieveConfig& cfg = SieveConfig{},
                                              SieveStats* stats_out = nullptr,
                                              EncodeContext<PT>* ctx_opt = nullptr) {
    detail::ScopedCanonicalFPEnv fp_guard;
    detail::CodecWorkspace<PT>* ws = (ctx_opt && num_threads <= 1) ? ctx_opt->ensure() : nullptr;
    return detail::compress_impl<PT>(src, n_elems, dims, out, out_bytes, num_threads, cfg, stats_out, ws);
}

template <typename PT>
inline DecodeStatus compress_checked(const PT* __restrict src,
                                     size_t n_elems,
                                     const std::vector<uint32_t>& dims,
                                     std::vector<uint8_t>& out,
                                     size_t& out_bytes,
                                     const SieveConfig& cfg = SieveConfig{},
                                     SieveStats* stats_out = nullptr,
                                     EncodeContext<PT>* ctx_opt = nullptr) {
    return compress_parallel_checked<PT>(src, n_elems, dims, out, out_bytes, 1, cfg, stats_out, ctx_opt);
}

template <typename PT>
inline size_t compress_parallel(const PT* __restrict src,
                                size_t n_elems,
                                const std::vector<uint32_t>& dims,
                                std::vector<uint8_t>& out,
                                int num_threads,
                                const SieveConfig& cfg = SieveConfig{},
                                SieveStats* stats_out = nullptr,
                                EncodeContext<PT>* ctx_opt = nullptr) {
    size_t cb = 0;
    DecodeStatus st = compress_parallel_checked<PT>(src, n_elems, dims, out, cb, num_threads, cfg, stats_out, ctx_opt);
    return (st == DecodeStatus::Ok) ? cb : 0;
}

template <typename PT>
inline size_t compress(const PT* __restrict src,
                       size_t n_elems,
                       const std::vector<uint32_t>& dims,
                       std::vector<uint8_t>& out,
                       const SieveConfig& cfg = SieveConfig{},
                       SieveStats* stats_out = nullptr,
                       EncodeContext<PT>* ctx_opt = nullptr) {
    return compress_parallel<PT>(src, n_elems, dims, out, 1, cfg, stats_out, ctx_opt);
}

template <typename PT>
inline DecodeStatus decompress_parallel_checked(const uint8_t* __restrict comp,
                                                size_t comp_bytes,
                                                PT* __restrict dst_pt,
                                                size_t dst_cap_elems,
                                                size_t& out_elems,
                                                int num_threads,
                                                const SieveConfig& cfg = SieveConfig{},
                                                SieveStats* stats_out = nullptr,
                                                DecodeContext<PT>* ctx_opt = nullptr) noexcept {
    detail::ScopedCanonicalFPEnv fp_guard;
    SieveStats local_stats;
    SieveStats& stats = stats_out ? *stats_out : local_stats;
    detail::DecodeWorkspace<PT>* ws = (ctx_opt && num_threads <= 1) ? ctx_opt->ensure() : nullptr;
    return detail::decompress_impl<PT>(comp, comp_bytes, dst_pt, dst_cap_elems, num_threads, cfg, stats, out_elems, ws);
}

template <typename PT>
inline DecodeStatus decompress_checked(const uint8_t* __restrict comp,
                                       size_t comp_bytes,
                                       PT* __restrict dst_pt,
                                       size_t dst_cap_elems,
                                       size_t& out_elems,
                                       const SieveConfig& cfg = SieveConfig{},
                                       SieveStats* stats_out = nullptr,
                                       DecodeContext<PT>* ctx_opt = nullptr) noexcept {
    return decompress_parallel_checked<PT>(comp, comp_bytes, dst_pt, dst_cap_elems, out_elems, 1, cfg, stats_out, ctx_opt);
}

// One-shot checked range query: validates the full SF04 index in Theta(T) and decodes the requested range.
// For O(1) repeated range queries without per-call validation/allocation, use Sf04Reader<PT> + DecodeContext<PT>.
template <typename PT>
inline DecodeStatus decompress_range_checked(const uint8_t* __restrict comp,
                                             size_t comp_bytes,
                                             size_t start_elem,
                                             size_t count_elems,
                                             PT* __restrict dst_pt,
                                             size_t dst_cap_elems,
                                             const SieveConfig& cfg = SieveConfig{},
                                             size_t* bytes_read_out = nullptr,
                                             RangeStats* range_stats_out = nullptr) noexcept {
    if (bytes_read_out) *bytes_read_out = 0;
    if (range_stats_out) *range_stats_out = RangeStats{};
    Sf04Reader<PT> reader;
    DecodeStatus st = reader.open(comp, comp_bytes);
    if (st != DecodeStatus::Ok) return st;
    DecodeContext<PT> ctx;
    RangeStats rs;
    st = reader.read_range(start_elem, count_elems, dst_pt, dst_cap_elems, ctx, cfg, &rs);
    if (st == DecodeStatus::Ok) {
        if (bytes_read_out) *bytes_read_out = rs.tile_payload_bytes;
        if (range_stats_out) *range_stats_out = rs;
    }
    return st;
}

} // namespace sievefp_v31
