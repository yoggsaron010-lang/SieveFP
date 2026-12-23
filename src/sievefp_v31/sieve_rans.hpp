#pragma once

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <limits>
#include <vector>

namespace sievefp_v31 {

struct RansScratch {
    uint16_t wbuf[4][4112];
    std::vector<uint16_t> dyn_wbuf[4];
    uint8_t lbuf[24576];
    std::vector<uint8_t> dyn_lbuf;
    alignas(64) uint32_t rans_lut[512];
    alignas(64) uint16_t huf_dec[512];
};

namespace detail_entropy {

static constexpr uint32_t ENT_PROB_BITS = 9;
static constexpr uint32_t ENT_PROB_SCALE = 1u << ENT_PROB_BITS; // 512
static constexpr uint32_t RANS_L = 1u << 16;

inline void normalize_freqs_512(const uint32_t* counts, int max_sym, uint32_t total,
                                uint32_t* freqs) noexcept {
    std::memset(freqs, 0, size_t(max_sym + 1) * sizeof(uint32_t));
    if (total == 0) return;

    int best_s = 0;
    uint32_t best_c = 0;
    uint32_t sum = 0;

    for (int s = 0; s <= max_sym; ++s) {
        uint32_t c = counts[s];
        if (c == 0) continue;
        uint32_t f = uint32_t((uint64_t(c) * ENT_PROB_SCALE) / total);
        if (f == 0) f = 1;
        freqs[s] = f;
        sum += f;
        if (c > best_c) {
            best_c = c;
            best_s = s;
        }
    }

    if (sum < ENT_PROB_SCALE) {
        freqs[best_s] += (ENT_PROB_SCALE - sum);
    } else if (sum > ENT_PROB_SCALE) {
        uint32_t excess = sum - ENT_PROB_SCALE;
        while (excess > 0) {
            int max_idx = -1;
            uint32_t max_f = 1;
            for (int s = 0; s <= max_sym; ++s) {
                if (freqs[s] > max_f) {
                    max_f = freqs[s];
                    max_idx = s;
                }
            }
            if (max_idx < 0) break;
            uint32_t take = std::min(excess, freqs[max_idx] - 1u);
            freqs[max_idx] -= take;
            excess -= take;
        }
    }
}

inline void build_huf_lengths(const uint32_t* counts, int max_sym, uint8_t* lens) noexcept {
    std::memset(lens, 0, size_t(max_sym + 1));

    struct SymItem {
        uint32_t c;
        uint16_t sym;
    };
    SymItem act[256];
    int n_act = 0;
    for (int s = 0; s <= max_sym; ++s) {
        if (counts[s] > 0) {
            act[n_act++] = {counts[s], uint16_t(s)};
        }
    }
    if (n_act <= 1) {
        if (n_act == 1) lens[act[0].sym] = 1;
        return;
    }

    std::sort(act, act + n_act, [](const SymItem& a, const SymItem& b) {
        return a.c != b.c ? (a.c < b.c) : (a.sym < b.sym);
    });

    uint64_t weight[512];
    int parent[512];
    int n_nodes = n_act;
    for (int i = 0; i < n_act; ++i) {
        weight[i] = act[i].c;
        parent[i] = -1;
    }
    int i_leaf = 0;
    int i_int = n_act;
    int q_int_tail = n_act;

    auto pop_min = [&]() -> int {
        if (i_leaf < n_act && (i_int >= q_int_tail || weight[i_leaf] <= weight[i_int])) {
            return i_leaf++;
        }
        return i_int++;
    };

    for (int step = 0; step < n_act - 1; ++step) {
        int a = pop_min();
        int b = pop_min();
        weight[n_nodes] = weight[a] + weight[b];
        parent[n_nodes] = -1;
        parent[a] = n_nodes;
        parent[b] = n_nodes;
        n_nodes++;
        q_int_tail = n_nodes;
    }

    uint32_t depth[256];
    uint32_t kraft = 0;
    for (int i = 0; i < n_act; ++i) {
        uint32_t d = 0;
        int cur = i;
        while (parent[cur] >= 0) {
            cur = parent[cur];
            ++d;
        }
        if (d > ENT_PROB_BITS) d = ENT_PROB_BITS;
        if (d < 1) d = 1;
        depth[i] = d;
        kraft += (ENT_PROB_SCALE >> d);
    }

    // Phase A: while kraft > 512, lengthen least-frequent symbols with depth < 9
    while (kraft > ENT_PROB_SCALE) {
        int pick = -1;
        uint32_t best_d = 0;
        for (int i = 0; i < n_act; ++i) {
            if (depth[i] < ENT_PROB_BITS && depth[i] > best_d) {
                best_d = depth[i];
                pick = i;
            }
        }
        if (pick < 0) break;
        kraft -= (ENT_PROB_SCALE >> (depth[pick] + 1));
        depth[pick] += 1;
    }

    // Phase B: while kraft < 512, shorten most-frequent valid symbol whose weight <= gap
    while (kraft < ENT_PROB_SCALE) {
        uint32_t gap = ENT_PROB_SCALE - kraft;
        int pick = -1;
        for (int i = n_act - 1; i >= 0; --i) {
            if (depth[i] >= 2) {
                uint32_t add = ENT_PROB_SCALE >> depth[i];
                if (add <= gap) {
                    pick = i;
                    break;
                }
            }
        }
        if (pick < 0) break;
        kraft += (ENT_PROB_SCALE >> depth[pick]);
        depth[pick] -= 1;
    }

    for (int i = 0; i < n_act; ++i) {
        lens[act[i].sym] = uint8_t(depth[i]);
    }
}

inline void build_huf_enc_codes_msb(const uint8_t* lens, int max_sym, uint16_t* codes_msb) noexcept {
    uint32_t bl_count[ENT_PROB_BITS + 1] = {};
    for (int s = 0; s <= max_sym; ++s) {
        if (lens[s] > 0) bl_count[lens[s]]++;
    }
    uint32_t next_code[ENT_PROB_BITS + 1] = {};
    uint32_t code = 0;
    for (uint32_t b = 1; b <= ENT_PROB_BITS; ++b) {
        code = (code + bl_count[b - 1]) << 1;
        next_code[b] = code;
    }
    for (int s = 0; s <= max_sym; ++s) {
        uint8_t l = lens[s];
        codes_msb[s] = (l > 0) ? uint16_t(next_code[l]++) : 0;
    }
}

inline void build_huf_dec_table_msb(const uint8_t* lens, int max_sym, uint16_t* hdec) noexcept {
    uint16_t codes_msb[256];
    build_huf_enc_codes_msb(lens, max_sym, codes_msb);
    for (int s = 0; s <= max_sym; ++s) {
        uint32_t l = lens[s];
        if (l == 0) continue;
        uint32_t c = codes_msb[s];
        uint32_t shift = ENT_PROB_BITS - l;
        uint16_t entry = uint16_t((uint32_t(s) << 4) | l);
        std::fill_n(hdec + (c << shift), size_t(1u << shift), entry);
    }
}

inline size_t write_u32_le(uint8_t* p, uint32_t v) noexcept {
    std::memcpy(p, &v, 4);
    return 4;
}

inline uint32_t read_u32_le(const uint8_t* p) noexcept {
    uint32_t v;
    std::memcpy(&v, p, 4);
    return v;
}

inline uint64_t read_u64_le(const uint8_t* p) noexcept {
    uint64_t v;
    std::memcpy(&v, p, 8);
    return v;
}

inline size_t write_u16_le(uint8_t* p, uint16_t v) noexcept {
    std::memcpy(p, &v, 2);
    return 2;
}

inline uint16_t read_u16_le(const uint8_t* p) noexcept {
    uint16_t v;
    std::memcpy(&v, p, 2);
    return v;
}

} // namespace detail_entropy

// Tag 0: CONST (2 bytes)
// Tag 1: RAW   (1 + len bytes)
// Tag 2: HUF4  (4-lane interleaved MSB-first canonical Huffman, max_bits=9)
// Tag 3: RANS4 (4-way branchless 9-bit rANS + 2-byte zero guard)
inline size_t rans_compress_u8(const uint8_t* src, size_t len, uint8_t* dst,
                               RansScratch& ws, int max_alpha = 256,
                               bool allow_huf = true) noexcept {
    using namespace detail_entropy;
    if (len == 0) {
        dst[0] = 1;
        return 1;
    }

    const int clamp_alpha = std::clamp(max_alpha, 1, 256);
    uint32_t counts[256] = {};
    for (size_t i = 0; i < len; ++i) {
        counts[src[i]]++;
    }

    int max_sym = 0;
    int n_act = 0;
    uint32_t max_cnt = 0;
    uint8_t only_sym = src[0];
    for (int s = 0; s < clamp_alpha; ++s) {
        if (counts[s] > 0) {
            max_sym = s;
            n_act++;
            only_sym = uint8_t(s);
            if (counts[s] > max_cnt) max_cnt = counts[s];
        }
    }
    for (int s = clamp_alpha; s < 256; ++s) {
        if (counts[s] > 0) {
            max_sym = s;
            n_act++;
            only_sym = uint8_t(s);
            if (counts[s] > max_cnt) max_cnt = counts[s];
        }
    }

    if (n_act <= 1) {
        dst[0] = 0;
        dst[1] = only_sym;
        return 2;
    }

    if (len < 16) {
        dst[0] = 1;
        std::memcpy(dst + 1, src, len);
        return 1 + len;
    }

    // Dispatch: HUF4 when p_max < 75% (max_cnt * 4 < len * 3) and allowed; else RANS4
    if (allow_huf && uint64_t(max_cnt) * 4ULL < uint64_t(len) * 3ULL) {
        uint8_t lens[256];
        build_huf_lengths(counts, max_sym, lens);
        uint16_t codes_msb[256];
        build_huf_enc_codes_msb(lens, max_sym, codes_msb);

        size_t pos = 0;
        dst[pos++] = 2; // HUF4 tag
        dst[pos++] = uint8_t(max_sym);
        uint8_t is_big = (len > 65535) ? 1 : 0;
        if (2 * n_act <= (max_sym / 2 + 1) && n_act <= 64) {
            dst[pos++] = uint8_t(0x80u | (is_big << 6) | uint8_t(n_act - 1));
            for (int s = 0; s <= max_sym; ++s) {
                if (lens[s] > 0) {
                    dst[pos++] = uint8_t(s);
                    dst[pos++] = lens[s];
                }
            }
        } else {
            dst[pos++] = uint8_t(is_big << 6);
            int nbytes = (max_sym + 2) / 2;
            for (int i = 0; i < nbytes; ++i) {
                uint8_t lo = lens[2 * i];
                uint8_t hi = (2 * i + 1 <= max_sym) ? lens[2 * i + 1] : 0;
                dst[pos++] = uint8_t(lo | (hi << 4));
            }
        }

        size_t slen_pos = pos;
        pos += is_big ? 16 : 8; // all 4 stream byte lengths

        const size_t max_huf_need = pos + (len * 9 + 7) / 8 + 64;
        uint8_t* tmp_buf = ws.lbuf;
        if (max_huf_need > sizeof(ws.lbuf)) {
            if (ws.dyn_lbuf.size() < max_huf_need) ws.dyn_lbuf.resize(max_huf_need);
            tmp_buf = ws.dyn_lbuf.data();
        }
        std::memcpy(tmp_buf, dst, pos);
        uint8_t* stream_base = tmp_buf + pos;

        size_t slen[4] = {};
        for (int k = 0; k < 4; ++k) {
            uint8_t* out = stream_base;
            uint64_t bitbuf = 0;
            int bitpos = 0;
            for (size_t i = size_t(k); i < len; i += 4) {
                uint8_t sym = src[i];
                uint32_t l = lens[sym];
                bitbuf = (bitbuf << l) | uint64_t(codes_msb[sym]);
                bitpos += int(l);
                if (bitpos >= 32) {
                    bitpos -= 32;
                    uint32_t w32 = __builtin_bswap32(uint32_t(bitbuf >> bitpos));
                    std::memcpy(out, &w32, 4);
                    out += 4;
                    bitbuf &= (bitpos == 0) ? 0ULL : ((1ULL << bitpos) - 1ULL);
                }
            }
            if (bitpos > 0) {
                uint32_t rem = uint32_t(bitbuf << (32 - bitpos));
                int nrem = (bitpos + 7) >> 3;
                for (int b = 0; b < nrem; ++b) {
                    *out++ = uint8_t(rem >> (24 - b * 8));
                }
            }
            slen[k] = size_t(out - stream_base);
            stream_base = out;
        }

        size_t total_len = size_t(stream_base - tmp_buf);
        if (total_len >= 1 + len) {
            dst[0] = 1;
            std::memcpy(dst + 1, src, len);
            return 1 + len;
        }
        if (is_big) {
            for (int k = 0; k < 4; ++k) write_u32_le(tmp_buf + slen_pos + 4 * k, uint32_t(slen[k]));
        } else {
            for (int k = 0; k < 4; ++k) write_u16_le(tmp_buf + slen_pos + 2 * k, uint16_t(slen[k]));
        }
        std::memcpy(dst, tmp_buf, total_len);
        return total_len;
    }

    // RANS4 path (9-bit prob scale = 512, 2 KB LUT, 2-byte zero tail guard)
    uint32_t freqs[256];
    normalize_freqs_512(counts, max_sym, uint32_t(len), freqs);

    uint32_t cum[256];
    uint64_t rcp[256];
    uint32_t c_acc = 0;
    for (int s = 0; s <= max_sym; ++s) {
        cum[s] = c_acc;
        c_acc += freqs[s];
        if (freqs[s] > 0) {
            rcp[s] = ((1ULL << 41) + freqs[s] - 1) / freqs[s];
        } else {
            rcp[s] = 0;
        }
    }

    const size_t max_words_per_lane = (len / 4) + 16;
    uint16_t* lane_buf[4];
    size_t lane_cap[4];
    for (int k = 0; k < 4; ++k) {
        if (max_words_per_lane <= 4112) {
            lane_buf[k] = ws.wbuf[k];
            lane_cap[k] = 4112;
        } else {
            if (ws.dyn_wbuf[k].size() < max_words_per_lane) {
                ws.dyn_wbuf[k].resize(max_words_per_lane);
            }
            lane_buf[k] = ws.dyn_wbuf[k].data();
            lane_cap[k] = max_words_per_lane;
        }
    }

    uint16_t* wptr[4] = {
        lane_buf[0] + lane_cap[0],
        lane_buf[1] + lane_cap[1],
        lane_buf[2] + lane_cap[2],
        lane_buf[3] + lane_cap[3]
    };
    uint32_t x[4] = {RANS_L, RANS_L, RANS_L, RANS_L};

    size_t i = len;
    while (i > 0) {
        --i;
        int lane = int(i & 3u);
        uint8_t s = src[i];
        uint32_t f = freqs[s];
        uint32_t st = x[lane];
        uint32_t x_max = ((RANS_L >> ENT_PROB_BITS) << 16) * f; // 2^23 * f
        if (st >= x_max) {
            *--wptr[lane] = uint16_t(st & 0xFFFFu);
            st >>= 16;
        }
        uint32_t q = uint32_t((static_cast<unsigned __int128>(st) * rcp[s]) >> 41);
        uint32_t rem = st - q * f;
        x[lane] = (q << ENT_PROB_BITS) + rem + cum[s];
    }

    size_t nw[4];
    size_t words_bytes = 0;
    for (int k = 0; k < 4; ++k) {
        nw[k] = size_t((lane_buf[k] + lane_cap[k]) - wptr[k]);
        words_bytes += nw[k] * 2;
    }

    size_t pos = 0;
    dst[pos++] = 3; // RANS4 tag
    dst[pos++] = uint8_t(max_sym);
    uint8_t is_big = (len > 65535) ? 1 : 0;
    bool use_sparse = (3 * n_act < max_sym + 1) && (n_act <= 64);
    if (use_sparse) {
        dst[pos++] = uint8_t(0x80u | (is_big << 6) | uint8_t(n_act - 1));
        for (int s = 0; s <= max_sym; ++s) {
            if (freqs[s] > 0) {
                dst[pos++] = uint8_t(s);
                pos += write_u16_le(dst + pos, uint16_t(freqs[s]));
            }
        }
    } else {
        dst[pos++] = uint8_t(is_big << 6);
        for (int s = 0; s <= max_sym; ++s) {
            uint32_t f = freqs[s];
            if (f < 128) {
                dst[pos++] = uint8_t(f);
            } else {
                dst[pos++] = uint8_t(0x80u | (f & 0x7Fu));
                dst[pos++] = uint8_t(f >> 7);
            }
        }
    }

    size_t hdr_states = pos + 16 + (is_big ? 16 : 8);
    if (hdr_states + words_bytes + 2 >= 1 + len) {
        dst[0] = 1;
        std::memcpy(dst + 1, src, len);
        return 1 + len;
    }

    for (int k = 0; k < 4; ++k) pos += write_u32_le(dst + pos, x[k]);
    if (is_big) {
        for (int k = 0; k < 4; ++k) pos += write_u32_le(dst + pos, uint32_t(nw[k] * 2));
    } else {
        for (int k = 0; k < 4; ++k) pos += write_u16_le(dst + pos, uint16_t(nw[k] * 2));
    }
    for (int k = 0; k < 4; ++k) {
        size_t nb = nw[k] * 2;
        if (nb > 0) {
            std::memcpy(dst + pos, wptr[k], nb);
            pos += nb;
        }
    }
    // 2-byte zero guard so branchless CMOV decode can safely speculate read_u16_le
    dst[pos++] = 0;
    dst[pos++] = 0;
    return pos;
}

inline bool rans_decompress_u8_safe(const uint8_t* src,
                                     size_t comp_avail,
                                     size_t expected_len,
                                     uint8_t* dst,
                                     RansScratch& ws,
                                     size_t& consumed_out) noexcept {
    using namespace detail_entropy;
    consumed_out = 0;
    if (src == nullptr || (expected_len > 0 && dst == nullptr)) {
        return false;
    }
    if (expected_len == 0) {
        if (comp_avail < 1 || src[0] != 1) return false;
        consumed_out = 1;
        return true;
    }
    if (comp_avail < 1) return false;

    const uint8_t tag = src[0];
    if (tag == 0) {
        if (comp_avail < 2) return false;
        std::memset(dst, src[1], expected_len);
        consumed_out = 2;
        return true;
    }
    if (tag == 1) {
        if (comp_avail - 1 < expected_len) return false;
        std::memcpy(dst, src + 1, expected_len);
        consumed_out = 1 + expected_len;
        return true;
    }

    if (tag == 2) {
        // HUF4: 11-register interleaved MSB-first canonical Huffman (MAX_BITS=9, 1 KB table)
        if (comp_avail < 3) return false;
        const int max_sym = int(src[1]);
        const uint8_t fmt = src[2];
        size_t pos = 3;

        uint8_t lens[256] = {};
        const bool is_sparse = (fmt & 0x80u) != 0;
        const bool is_big = (fmt & 0x40u) != 0;
        if (is_sparse) {
            int n_act = int(fmt & 0x3Fu) + 1;
            if (comp_avail - pos < size_t(n_act) * 2) return false;
            for (int i = 0; i < n_act; ++i) {
                uint8_t s = src[pos++];
                uint8_t l = src[pos++];
                if (int(s) > max_sym || l == 0 || l > ENT_PROB_BITS) return false;
                lens[s] = l;
            }
        } else {
            size_t nbytes = size_t((max_sym + 2) / 2);
            if (comp_avail - pos < nbytes) return false;
            for (size_t i = 0; i < nbytes; ++i) {
                uint8_t b = src[pos++];
                lens[2 * i] = b & 0x0Fu;
                if (2 * i + 1 <= size_t(max_sym)) lens[2 * i + 1] = b >> 4;
            }
        }

        uint32_t kraft = 0;
        int nz_syms = 0;
        for (int s = 0; s <= max_sym; ++s) {
            if (lens[s] > ENT_PROB_BITS) return false;
            if (lens[s] > 0) {
                kraft += (ENT_PROB_SCALE >> lens[s]);
                ++nz_syms;
            }
        }
        if (kraft != ENT_PROB_SCALE || nz_syms < 2) return false;

        const size_t slen_bytes = is_big ? 16 : 8;
        if (comp_avail - pos < slen_bytes) return false;
        size_t slen[4];
        if (is_big) {
            for (int k = 0; k < 4; ++k) { slen[k] = read_u32_le(src + pos); pos += 4; }
        } else {
            for (int k = 0; k < 4; ++k) { slen[k] = read_u16_le(src + pos); pos += 2; }
        }

        size_t rem = comp_avail - pos;
        size_t total_slen = 0;
        for (int k = 0; k < 4; ++k) {
            if (slen[k] > rem - total_slen) return false;
            total_slen += slen[k];
        }
        const size_t total_comp = pos + total_slen;

        build_huf_dec_table_msb(lens, max_sym, ws.huf_dec);
        const uint16_t* __restrict hdec = ws.huf_dec;

        const uint8_t* const s0 = src + pos;
        const uint8_t* const s1 = s0 + slen[0];
        const uint8_t* const s2 = s1 + slen[1];
        const uint8_t* const s3 = s2 + slen[2];

        size_t bi0 = 0, bi1 = 0, bi2 = 0, bi3 = 0;
        const size_t n_quads = expected_len / 4;
        size_t q = 0;
        uint8_t* __restrict out = dst;

        while (q + 6 <= n_quads &&
               (bi0 >> 3) <= slen[0] &&
               (bi1 >> 3) <= slen[1] &&
               (bi2 >> 3) <= slen[2] &&
               (bi3 >> 3) + 8 <= slen[3]) {
            uint64_t bb0 = __builtin_bswap64(read_u64_le(s0 + (bi0 >> 3))) << (bi0 & 7);
            uint64_t bb1 = __builtin_bswap64(read_u64_le(s1 + (bi1 >> 3))) << (bi1 & 7);
            uint64_t bb2 = __builtin_bswap64(read_u64_le(s2 + (bi2 >> 3))) << (bi2 & 7);
            uint64_t bb3 = __builtin_bswap64(read_u64_le(s3 + (bi3 >> 3))) << (bi3 & 7);

            for (int u = 0; u < 6; ++u) {
                uint16_t e0 = hdec[bb0 >> 55];
                uint16_t e1 = hdec[bb1 >> 55];
                uint16_t e2 = hdec[bb2 >> 55];
                uint16_t e3 = hdec[bb3 >> 55];

                uint32_t l0 = e0 & 15u; bb0 <<= l0; bi0 += l0;
                uint32_t l1 = e1 & 15u; bb1 <<= l1; bi1 += l1;
                uint32_t l2 = e2 & 15u; bb2 <<= l2; bi2 += l2;
                uint32_t l3 = e3 & 15u; bb3 <<= l3; bi3 += l3;

                uint32_t out4 = (uint32_t(e0 >> 4))
                              | (uint32_t(e1 >> 4) << 8)
                              | (uint32_t(e2 >> 4) << 16)
                              | (uint32_t(e3 >> 4) << 24);
                std::memcpy(out, &out4, 4);
                out += 4;
            }
            q += 6;
        }

        auto load_tail_bb = [](const uint8_t* sk, size_t slen_k, size_t bit_off) noexcept -> uint64_t {
            size_t byte_off = bit_off >> 3;
            uint64_t w = 0;
            size_t avail = (byte_off < slen_k) ? std::min<size_t>(8, slen_k - byte_off) : 0;
            if (avail == 8) {
                std::memcpy(&w, sk + byte_off, 8);
            } else {
                for (size_t b = 0; b < avail; ++b) {
                    w |= uint64_t(sk[byte_off + b]) << (b * 8);
                }
            }
            return __builtin_bswap64(w) << (bit_off & 7);
        };

        const uint8_t* sk[4] = {s0, s1, s2, s3};
        size_t bis[4] = {bi0, bi1, bi2, bi3};
        for (size_t i = q * 4; i < expected_len; ++i) {
            int k = int(i & 3u);
            uint64_t bb = load_tail_bb(sk[k], slen[k], bis[k]);
            uint16_t ent = hdec[bb >> 55];
            dst[i] = uint8_t(ent >> 4);
            bis[k] += (ent & 15u);
        }
        for (int k = 0; k < 4; ++k) {
            if (((bis[k] + 7) >> 3) > slen[k]) return false;
        }
        consumed_out = total_comp;
        return true;
    }

    if (tag == 3) {
        // RANS4: 100% branchless 9-bit rANS (2 KB LUT + CMOV + 2-byte guard)
        if (comp_avail < 3) return false;
        const int max_sym = int(src[1]);
        const uint8_t fmt = src[2];
        size_t pos = 3;

        uint32_t freqs[256] = {};
        const bool is_sparse = (fmt & 0x80u) != 0;
        const bool is_big = (fmt & 0x40u) != 0;
        if (is_sparse) {
            int n_act = int(fmt & 0x3Fu) + 1;
            if (comp_avail - pos < size_t(n_act) * 3) return false;
            for (int i = 0; i < n_act; ++i) {
                uint8_t s = src[pos++];
                uint16_t f = read_u16_le(src + pos);
                pos += 2;
                if (int(s) > max_sym || f == 0) return false;
                freqs[s] = f;
            }
        } else {
            for (int s = 0; s <= max_sym; ++s) {
                if (pos >= comp_avail) return false;
                uint8_t b0 = src[pos++];
                if ((b0 & 0x80u) == 0) {
                    freqs[s] = b0;
                } else {
                    if (pos >= comp_avail) return false;
                    uint8_t b1 = src[pos++];
                    freqs[s] = uint32_t(b0 & 0x7Fu) | (uint32_t(b1) << 7);
                }
            }
        }

        uint32_t fsum = 0;
        for (int s = 0; s <= max_sym; ++s) {
            if (freqs[s] > ENT_PROB_SCALE) return false;
            fsum += freqs[s];
        }
        if (fsum != ENT_PROB_SCALE) return false;

        const size_t hdr_bytes = 16 + (is_big ? 16 : 8);
        if (comp_avail - pos < hdr_bytes) return false;

        uint32_t x[4];
        for (int k = 0; k < 4; ++k) {
            x[k] = read_u32_le(src + pos);
            pos += 4;
            if (x[k] < RANS_L) return false;
        }
        size_t blen[4];
        if (is_big) {
            for (int k = 0; k < 4; ++k) { blen[k] = read_u32_le(src + pos); pos += 4; }
        } else {
            for (int k = 0; k < 4; ++k) { blen[k] = read_u16_le(src + pos); pos += 2; }
        }
        for (int k = 0; k < 4; ++k) {
            if ((blen[k] & 1u) != 0) return false;
        }

        size_t rem = comp_avail - pos;
        if (rem < 2) return false;
        rem -= 2;
        size_t total_blen = 0;
        for (int k = 0; k < 4; ++k) {
            if (blen[k] > rem - total_blen) return false;
            total_blen += blen[k];
        }
        const size_t total_comp = pos + total_blen + 2;

        // Build 2 KB LUT
        uint32_t slot = 0;
        uint32_t* __restrict lut = ws.rans_lut;
        for (int s = 0; s <= max_sym; ++s) {
            uint32_t f = freqs[s];
            if (f == 0) continue;
            uint32_t sym_f = (uint32_t(s) << 18) | f;
            for (uint32_t b = 0; b < f; ++b) {
                lut[slot++] = sym_f | (b << 9);
            }
        }

        const uint8_t* p0 = src + pos;
        const uint8_t* e0 = p0 + blen[0];
        const uint8_t* p1 = e0;
        const uint8_t* e1 = p1 + blen[1];
        const uint8_t* p2 = e1;
        const uint8_t* e2 = p2 + blen[2];
        const uint8_t* p3 = e2;
        const uint8_t* e3 = p3 + blen[3];

        uint32_t x0 = x[0], x1 = x[1], x2 = x[2], x3 = x[3];
        size_t i = 0;
        for (; i + 4 <= expected_len; i += 4) {
            uint32_t l0 = lut[x0 & 511u];
            uint32_t l1 = lut[x1 & 511u];
            uint32_t l2 = lut[x2 & 511u];
            uint32_t l3 = lut[x3 & 511u];

            uint32_t out4 = (l0 >> 18)
                          | ((l1 >> 18) << 8)
                          | ((l2 >> 18) << 16)
                          | ((l3 >> 18) << 24);
            std::memcpy(dst + i, &out4, 4);

            x0 = (l0 & 0x1FFu) * (x0 >> 9) + ((l0 >> 9) & 0x1FFu);
            x1 = (l1 & 0x1FFu) * (x1 >> 9) + ((l1 >> 9) & 0x1FFu);
            x2 = (l2 & 0x1FFu) * (x2 >> 9) + ((l2 >> 9) & 0x1FFu);
            x3 = (l3 & 0x1FFu) * (x3 >> 9) + ((l3 >> 9) & 0x1FFu);

            uint32_t m0 = (x0 < RANS_L) & (p0 < e0); x0 = m0 ? ((x0 << 16) | read_u16_le(p0)) : x0; p0 += m0 * 2;
            uint32_t m1 = (x1 < RANS_L) & (p1 < e1); x1 = m1 ? ((x1 << 16) | read_u16_le(p1)) : x1; p1 += m1 * 2;
            uint32_t m2 = (x2 < RANS_L) & (p2 < e2); x2 = m2 ? ((x2 << 16) | read_u16_le(p2)) : x2; p2 += m2 * 2;
            uint32_t m3 = (x3 < RANS_L) & (p3 < e3); x3 = m3 ? ((x3 << 16) | read_u16_le(p3)) : x3; p3 += m3 * 2;
        }

        uint32_t xs[4] = {x0, x1, x2, x3};
        const uint8_t* ps[4] = {p0, p1, p2, p3};
        const uint8_t* es[4] = {e0, e1, e2, e3};
        for (; i < expected_len; ++i) {
            int k = int(i & 3u);
            uint32_t lk = lut[xs[k] & 511u];
            dst[i] = uint8_t(lk >> 18);
            xs[k] = (lk & 0x1FFu) * (xs[k] >> 9) + ((lk >> 9) & 0x1FFu);
            uint32_t mk = (xs[k] < RANS_L) & (ps[k] < es[k]);
            xs[k] = mk ? ((xs[k] << 16) | read_u16_le(ps[k])) : xs[k];
            ps[k] += mk * 2;
        }
        if (ps[0] != e0 || ps[1] != e1 || ps[2] != e2 || ps[3] != e3 ||
            xs[0] != RANS_L || xs[1] != RANS_L || xs[2] != RANS_L || xs[3] != RANS_L) {
            return false;
        }
        consumed_out = total_comp;
        return true;
    }

    return false;
}

inline size_t rans_decompress_u8(const uint8_t* src, size_t expected_len, uint8_t* dst,
                                 RansScratch& ws) noexcept {
    size_t consumed = 0;
    if (!rans_decompress_u8_safe(src, std::numeric_limits<size_t>::max(), expected_len, dst, ws, consumed)) {
        return 0;
    }
    return consumed;
}

inline size_t rans_decompress_u8(const uint8_t* src, size_t expected_len, uint8_t* dst) {
    thread_local static RansScratch tl_ws;
    return rans_decompress_u8(src, expected_len, dst, tl_ws);
}

} // namespace sievefp_v31
