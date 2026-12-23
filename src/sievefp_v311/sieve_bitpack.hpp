#pragma once

#include <cstdint>
#include <cstring>
#include <immintrin.h>

namespace sievefp_v31 {

// Exact packed byte size for fixed-width K-bit lanes (matching pack/unpack below).
// For n = 256 (standard subblock), u32 = 32 * K bytes, u64 = 32 * K bytes (ZERO padding waste!).
inline size_t packed_bytes_u32(size_t n, int k) {
    if (k <= 0 || n == 0) return 0;
    if (k >= 32) return n * 4;
    size_t n8 = n & ~size_t(7);
    size_t n_words = ((n8 >> 3) * (size_t)k + 31) >> 5;
    size_t tail = n - n8;
    size_t tail_bytes = (tail * (size_t)k + 7) >> 3;
    return n_words * 32 + tail_bytes;
}

inline size_t packed_bytes_u64(size_t n, int k) {
    if (k <= 0 || n == 0) return 0;
    if (k >= 64) return n * 8;
    size_t n4 = n & ~size_t(3);
    size_t n_words = ((n4 >> 2) * (size_t)k + 63) >> 6;
    size_t tail = n - n4;
    size_t tail_bytes = (tail * (size_t)k + 7) >> 3;
    return n_words * 32 + tail_bytes;
}

namespace bp_detail {

template <int K>
inline size_t pack_u32_k(const uint32_t* __restrict in, size_t n, uint8_t* __restrict out) {
    constexpr uint32_t mask = (1u << K) - 1u;
    const __m256i vmask = _mm256_set1_epi32((int)mask);
    size_t n8 = n & ~size_t(7);
    uint8_t* op = out;

    __m256i acc = _mm256_setzero_si256();
    int bp = 0;
    for (size_t i = 0; i < n8; i += 8) {
        __m256i v = _mm256_and_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(in + i)), vmask);
        acc = _mm256_or_si256(acc, _mm256_slli_epi32(v, bp));
        if (bp + K >= 32) {
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(op), acc);
            op += 32;
            int spill = bp + K - 32;
            acc = (spill > 0) ? _mm256_srli_epi32(v, 32 - bp) : _mm256_setzero_si256();
            bp = spill;
        } else {
            bp += K;
        }
    }
    if (bp > 0) {
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(op), acc);
        op += 32;
    }

    size_t tail = n - n8;
    if (tail > 0) {
        uint64_t bitbuf = 0;
        int bbits = 0;
        for (size_t i = n8; i < n; ++i) {
            bitbuf |= (uint64_t)(in[i] & mask) << bbits;
            bbits += K;
            while (bbits >= 8) {
                *op++ = (uint8_t)(bitbuf & 0xFFu);
                bitbuf >>= 8;
                bbits -= 8;
            }
        }
        if (bbits > 0) *op++ = (uint8_t)(bitbuf & 0xFFu);
    }
    return (size_t)(op - out);
}

template <int K>
inline size_t unpack_u32_k(const uint8_t* __restrict in, size_t n, uint32_t* __restrict out) {
    constexpr uint32_t mask = (1u << K) - 1u;
    const __m256i vmask = _mm256_set1_epi32((int)mask);
    size_t n8 = n & ~size_t(7);
    const uint8_t* ip = in;

    if (n8 > 0) {
        __m256i cur = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(ip));
        ip += 32;
        int bp = 0;
        for (size_t i = 0; i < n8; i += 8) {
            __m256i v = _mm256_srli_epi32(cur, bp);
            if (bp + K >= 32) {
                int need = bp + K - 32;
                if (need > 0 || (i + 8 < n8)) {
                    __m256i nxt = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(ip));
                    ip += 32;
                    if (need > 0) {
                        v = _mm256_or_si256(v, _mm256_slli_epi32(nxt, 32 - bp));
                    }
                    cur = nxt;
                    bp = need;
                } else {
                    bp = 0;
                }
            } else {
                bp += K;
            }
            v = _mm256_and_si256(v, vmask);
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(out + i), v);
        }
    }

    size_t tail = n - n8;
    if (tail > 0) {
        uint64_t bitbuf = 0;
        int bbits = 0;
        for (size_t i = n8; i < n; ++i) {
            while (bbits < K) {
                bitbuf |= (uint64_t)(*ip++) << bbits;
                bbits += 8;
            }
            out[i] = (uint32_t)(bitbuf & mask);
            bitbuf >>= K;
            bbits -= K;
        }
    }
    return (size_t)(ip - in);
}

template <int K>
inline size_t pack_u64_k(const uint64_t* __restrict in, size_t n, uint8_t* __restrict out) {
    constexpr uint64_t mask = (1ULL << K) - 1ULL;
    const __m256i vmask = _mm256_set1_epi64x((long long)mask);
    size_t n4 = n & ~size_t(3);
    uint8_t* op = out;

    __m256i acc = _mm256_setzero_si256();
    int bp = 0;
    for (size_t i = 0; i < n4; i += 4) {
        __m256i v = _mm256_and_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(in + i)), vmask);
        acc = _mm256_or_si256(acc, _mm256_slli_epi64(v, bp));
        if (bp + K >= 64) {
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(op), acc);
            op += 32;
            int spill = bp + K - 64;
            acc = (spill > 0) ? _mm256_srli_epi64(v, 64 - bp) : _mm256_setzero_si256();
            bp = spill;
        } else {
            bp += K;
        }
    }
    if (bp > 0) {
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(op), acc);
        op += 32;
    }

    size_t tail = n - n4;
    if (tail > 0) {
        __extension__ using u128 = unsigned __int128;
        u128 bitbuf = 0;
        int bbits = 0;
        for (size_t i = n4; i < n; ++i) {
            bitbuf |= ((u128)(in[i] & mask)) << bbits;
            bbits += K;
            while (bbits >= 8) {
                *op++ = (uint8_t)(bitbuf & 0xFFu);
                bitbuf >>= 8;
                bbits -= 8;
            }
        }
        if (bbits > 0) *op++ = (uint8_t)(bitbuf & 0xFFu);
    }
    return (size_t)(op - out);
}

template <int K>
inline size_t unpack_u64_k(const uint8_t* __restrict in, size_t n, uint64_t* __restrict out) {
    constexpr uint64_t mask = (1ULL << K) - 1ULL;
    const __m256i vmask = _mm256_set1_epi64x((long long)mask);
    size_t n4 = n & ~size_t(3);
    const uint8_t* ip = in;

    if (n4 > 0) {
        __m256i cur = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(ip));
        ip += 32;
        int bp = 0;
        for (size_t i = 0; i < n4; i += 4) {
            __m256i v = _mm256_srli_epi64(cur, bp);
            if (bp + K >= 64) {
                int need = bp + K - 64;
                if (need > 0 || (i + 4 < n4)) {
                    __m256i nxt = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(ip));
                    ip += 32;
                    if (need > 0) {
                        v = _mm256_or_si256(v, _mm256_slli_epi64(nxt, 64 - bp));
                    }
                    cur = nxt;
                    bp = need;
                } else {
                    bp = 0;
                }
            } else {
                bp += K;
            }
            v = _mm256_and_si256(v, vmask);
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(out + i), v);
        }
    }

    size_t tail = n - n4;
    if (tail > 0) {
        __extension__ using u128 = unsigned __int128;
        u128 bitbuf = 0;
        int bbits = 0;
        for (size_t i = n4; i < n; ++i) {
            while (bbits < K) {
                bitbuf |= ((u128)(*ip++)) << bbits;
                bbits += 8;
            }
            out[i] = (uint64_t)(bitbuf & mask);
            bitbuf >>= K;
            bbits -= K;
        }
    }
    return (size_t)(ip - in);
}

} // namespace bp_detail

#define SIEVE_CASE_U32(K) case K: return bp_detail::pack_u32_k<K>(in, n, out);
#define SIEVE_UCASE_U32(K) case K: return bp_detail::unpack_u32_k<K>(in, n, out);

inline size_t pack_lo_u32(const uint32_t* __restrict in, size_t n, int k, uint8_t* __restrict out) {
    if (k <= 0 || n == 0) return 0;
    if (k >= 32) {
        std::memcpy(out, in, n * 4);
        return n * 4;
    }
    switch (k) {
        SIEVE_CASE_U32(1)  SIEVE_CASE_U32(2)  SIEVE_CASE_U32(3)  SIEVE_CASE_U32(4)
        SIEVE_CASE_U32(5)  SIEVE_CASE_U32(6)  SIEVE_CASE_U32(7)  SIEVE_CASE_U32(8)
        SIEVE_CASE_U32(9)  SIEVE_CASE_U32(10) SIEVE_CASE_U32(11) SIEVE_CASE_U32(12)
        SIEVE_CASE_U32(13) SIEVE_CASE_U32(14) SIEVE_CASE_U32(15) SIEVE_CASE_U32(16)
        SIEVE_CASE_U32(17) SIEVE_CASE_U32(18) SIEVE_CASE_U32(19) SIEVE_CASE_U32(20)
        SIEVE_CASE_U32(21) SIEVE_CASE_U32(22) SIEVE_CASE_U32(23) SIEVE_CASE_U32(24)
        SIEVE_CASE_U32(25) SIEVE_CASE_U32(26) SIEVE_CASE_U32(27) SIEVE_CASE_U32(28)
        SIEVE_CASE_U32(29) SIEVE_CASE_U32(30) SIEVE_CASE_U32(31)
        default: return 0;
    }
}

inline size_t unpack_lo_u32(const uint8_t* __restrict in, size_t n, int k, uint32_t* __restrict out) {
    if (n == 0) return 0;
    if (k <= 0) {
        std::memset(out, 0, n * 4);
        return 0;
    }
    if (k >= 32) {
        std::memcpy(out, in, n * 4);
        return n * 4;
    }
    switch (k) {
        SIEVE_UCASE_U32(1)  SIEVE_UCASE_U32(2)  SIEVE_UCASE_U32(3)  SIEVE_UCASE_U32(4)
        SIEVE_UCASE_U32(5)  SIEVE_UCASE_U32(6)  SIEVE_UCASE_U32(7)  SIEVE_UCASE_U32(8)
        SIEVE_UCASE_U32(9)  SIEVE_UCASE_U32(10) SIEVE_UCASE_U32(11) SIEVE_UCASE_U32(12)
        SIEVE_UCASE_U32(13) SIEVE_UCASE_U32(14) SIEVE_UCASE_U32(15) SIEVE_UCASE_U32(16)
        SIEVE_UCASE_U32(17) SIEVE_UCASE_U32(18) SIEVE_UCASE_U32(19) SIEVE_UCASE_U32(20)
        SIEVE_UCASE_U32(21) SIEVE_UCASE_U32(22) SIEVE_UCASE_U32(23) SIEVE_UCASE_U32(24)
        SIEVE_UCASE_U32(25) SIEVE_UCASE_U32(26) SIEVE_UCASE_U32(27) SIEVE_UCASE_U32(28)
        SIEVE_UCASE_U32(29) SIEVE_UCASE_U32(30) SIEVE_UCASE_U32(31)
        default: return 0;
    }
}

#undef SIEVE_CASE_U32
#undef SIEVE_UCASE_U32

#define SIEVE_CASE_U64(K) case K: return bp_detail::pack_u64_k<K>(in, n, out);
#define SIEVE_UCASE_U64(K) case K: return bp_detail::unpack_u64_k<K>(in, n, out);

inline size_t pack_lo_u64(const uint64_t* __restrict in, size_t n, int k, uint8_t* __restrict out) {
    if (k <= 0 || n == 0) return 0;
    if (k >= 64) {
        std::memcpy(out, in, n * 8);
        return n * 8;
    }
    switch (k) {
        SIEVE_CASE_U64(1)  SIEVE_CASE_U64(2)  SIEVE_CASE_U64(3)  SIEVE_CASE_U64(4)
        SIEVE_CASE_U64(5)  SIEVE_CASE_U64(6)  SIEVE_CASE_U64(7)  SIEVE_CASE_U64(8)
        SIEVE_CASE_U64(9)  SIEVE_CASE_U64(10) SIEVE_CASE_U64(11) SIEVE_CASE_U64(12)
        SIEVE_CASE_U64(13) SIEVE_CASE_U64(14) SIEVE_CASE_U64(15) SIEVE_CASE_U64(16)
        SIEVE_CASE_U64(17) SIEVE_CASE_U64(18) SIEVE_CASE_U64(19) SIEVE_CASE_U64(20)
        SIEVE_CASE_U64(21) SIEVE_CASE_U64(22) SIEVE_CASE_U64(23) SIEVE_CASE_U64(24)
        SIEVE_CASE_U64(25) SIEVE_CASE_U64(26) SIEVE_CASE_U64(27) SIEVE_CASE_U64(28)
        SIEVE_CASE_U64(29) SIEVE_CASE_U64(30) SIEVE_CASE_U64(31) SIEVE_CASE_U64(32)
        SIEVE_CASE_U64(33) SIEVE_CASE_U64(34) SIEVE_CASE_U64(35) SIEVE_CASE_U64(36)
        SIEVE_CASE_U64(37) SIEVE_CASE_U64(38) SIEVE_CASE_U64(39) SIEVE_CASE_U64(40)
        SIEVE_CASE_U64(41) SIEVE_CASE_U64(42) SIEVE_CASE_U64(43) SIEVE_CASE_U64(44)
        SIEVE_CASE_U64(45) SIEVE_CASE_U64(46) SIEVE_CASE_U64(47) SIEVE_CASE_U64(48)
        SIEVE_CASE_U64(49) SIEVE_CASE_U64(50) SIEVE_CASE_U64(51) SIEVE_CASE_U64(52)
        SIEVE_CASE_U64(53) SIEVE_CASE_U64(54) SIEVE_CASE_U64(55) SIEVE_CASE_U64(56)
        SIEVE_CASE_U64(57) SIEVE_CASE_U64(58) SIEVE_CASE_U64(59) SIEVE_CASE_U64(60)
        SIEVE_CASE_U64(61) SIEVE_CASE_U64(62) SIEVE_CASE_U64(63)
        default: return 0;
    }
}

inline size_t unpack_lo_u64(const uint8_t* __restrict in, size_t n, int k, uint64_t* __restrict out) {
    if (n == 0) return 0;
    if (k <= 0) {
        std::memset(out, 0, n * 8);
        return 0;
    }
    if (k >= 64) {
        std::memcpy(out, in, n * 8);
        return n * 8;
    }
    switch (k) {
        SIEVE_UCASE_U64(1)  SIEVE_UCASE_U64(2)  SIEVE_UCASE_U64(3)  SIEVE_UCASE_U64(4)
        SIEVE_UCASE_U64(5)  SIEVE_UCASE_U64(6)  SIEVE_UCASE_U64(7)  SIEVE_UCASE_U64(8)
        SIEVE_UCASE_U64(9)  SIEVE_UCASE_U64(10) SIEVE_UCASE_U64(11) SIEVE_UCASE_U64(12)
        SIEVE_UCASE_U64(13) SIEVE_UCASE_U64(14) SIEVE_UCASE_U64(15) SIEVE_UCASE_U64(16)
        SIEVE_UCASE_U64(17) SIEVE_UCASE_U64(18) SIEVE_UCASE_U64(19) SIEVE_UCASE_U64(20)
        SIEVE_UCASE_U64(21) SIEVE_UCASE_U64(22) SIEVE_UCASE_U64(23) SIEVE_UCASE_U64(24)
        SIEVE_UCASE_U64(25) SIEVE_UCASE_U64(26) SIEVE_UCASE_U64(27) SIEVE_UCASE_U64(28)
        SIEVE_UCASE_U64(29) SIEVE_UCASE_U64(30) SIEVE_UCASE_U64(31) SIEVE_UCASE_U64(32)
        SIEVE_UCASE_U64(33) SIEVE_UCASE_U64(34) SIEVE_UCASE_U64(35) SIEVE_UCASE_U64(36)
        SIEVE_UCASE_U64(37) SIEVE_UCASE_U64(38) SIEVE_UCASE_U64(39) SIEVE_UCASE_U64(40)
        SIEVE_UCASE_U64(41) SIEVE_UCASE_U64(42) SIEVE_UCASE_U64(43) SIEVE_UCASE_U64(44)
        SIEVE_UCASE_U64(45) SIEVE_UCASE_U64(46) SIEVE_UCASE_U64(47) SIEVE_UCASE_U64(48)
        SIEVE_UCASE_U64(49) SIEVE_UCASE_U64(50) SIEVE_UCASE_U64(51) SIEVE_UCASE_U64(52)
        SIEVE_UCASE_U64(53) SIEVE_UCASE_U64(54) SIEVE_UCASE_U64(55) SIEVE_UCASE_U64(56)
        SIEVE_UCASE_U64(57) SIEVE_UCASE_U64(58) SIEVE_UCASE_U64(59) SIEVE_UCASE_U64(60)
        SIEVE_UCASE_U64(61) SIEVE_UCASE_U64(62) SIEVE_UCASE_U64(63)
        default: return 0;
    }
}

#undef SIEVE_CASE_U64
#undef SIEVE_UCASE_U64

} // namespace sievefp_v31
