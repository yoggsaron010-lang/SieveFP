#pragma once
// Tier-1 native baselines for SieveFP-v3 (SPDP, pFPC, ZFP lossless, Chimp128, Patas, Zstd-MT).
// Wrapped cleanly in-memory with strict length checks and ASan-safe buffer padding.

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <type_traits>
#include <vector>

extern "C" {
#include "zfp.h"
#include "zstd.h"

size_t spdp_compress_mem(const uint8_t* src, size_t nbytes, uint8_t* dst, int level);
int spdp_decompress_mem(const uint8_t* src, size_t comp_bytes, uint8_t* dst, size_t orig_bytes);

size_t pfpc_compress_mem_f64(const double* src, size_t n_elems, uint8_t* dst);
int pfpc_decompress_mem_f64(const uint8_t* src, size_t comp_bytes, double* dst, size_t orig_elems);
}

#ifndef DUCKDB_API
#define DUCKDB_API
#endif
#include "chimp/chimp128.hpp"
#include "chimp/packed_data.hpp"
#include "patas/patas.hpp"

namespace tier1_baselines {

inline void store_u16_le(uint8_t* p, uint16_t v) { std::memcpy(p, &v, 2); }
inline void store_u32_le(uint8_t* p, uint32_t v) { std::memcpy(p, &v, 4); }
inline uint16_t load_u16_le(const uint8_t* p) { uint16_t v; std::memcpy(&v, p, 2); return v; }
inline uint32_t load_u32_le(const uint8_t* p) { uint32_t v; std::memcpy(&v, p, 4); return v; }

// ============================================================================
// 1. SPDP v1.1 (lossless byte/float compressor, default FCBench level=9)
// ============================================================================
inline size_t spdp_compress(const uint8_t* src, size_t nbytes, std::vector<uint8_t>& out, int level = 9) {
    // Wait: SPDP buffers chunks up to 8 MiB and worst-case expansion is ~1.15x + 64 bytes/chunk
    size_t n_chunks = (nbytes + (1u << 23) - 1) / (1u << 23);
    size_t max_out = nbytes + (nbytes >> 2) + 4096 + n_chunks * 1024;
    if (out.size() < max_out) out.resize(max_out);
    size_t csz = spdp_compress_mem(src, nbytes, out.data(), level);
    if (csz == 0) throw std::runtime_error("spdp_compress_mem failed");
    return csz;
}

inline void spdp_decompress(const uint8_t* comp, size_t comp_bytes, uint8_t* dst, size_t orig_bytes) {
    int rc = spdp_decompress_mem(comp, comp_bytes, dst, orig_bytes);
    if (rc != 0) throw std::runtime_error("spdp_decompress_mem failed");
}

// ============================================================================
// 2. pFPC (f64 lossless parallel predictor compressor)
// ============================================================================
inline size_t pfpc_compress_f64(const double* src, size_t n_elems, std::vector<uint8_t>& out) {
    size_t max_out = n_elems * sizeof(double) + (n_elems >> 1) + 65536;
    if (out.size() < max_out) out.resize(max_out);
    size_t csz = pfpc_compress_mem_f64(src, n_elems, out.data());
    if (csz == 0) throw std::runtime_error("pfpc_compress_mem_f64 failed");
    return csz;
}

inline void pfpc_decompress_f64(const uint8_t* comp, size_t comp_bytes, double* dst, size_t orig_elems) {
    int rc = pfpc_decompress_mem_f64(comp, comp_bytes, dst, orig_elems);
    if (rc != 0) throw std::runtime_error("pfpc_decompress_mem_f64 failed");
}

// ============================================================================
// 3. ZFP Lossless (reversible mode, MD aware, serial or OpenMP compress)
// ============================================================================
inline zfp_field* make_zfp_field(void* ptr, zfp_type type, const std::vector<uint32_t>& dims, size_t n_elems) {
    if (dims.empty() || dims.size() == 1) {
        size_t nx = dims.empty() ? n_elems : (size_t)dims[0];
        return zfp_field_1d(ptr, type, nx);
    }
    if (dims.size() == 2) {
        // C row-major [rows][cols] -> ZFP (nx=cols, ny=rows)
        return zfp_field_2d(ptr, type, (size_t)dims[1], (size_t)dims[0]);
    }
    if (dims.size() == 3) {
        return zfp_field_3d(ptr, type, (size_t)dims[2], (size_t)dims[1], (size_t)dims[0]);
    }
    // 4D or higher: fold outer dims into 4D or 3D
    if (dims.size() == 4) {
        return zfp_field_4d(ptr, type, (size_t)dims[3], (size_t)dims[2], (size_t)dims[1], (size_t)dims[0]);
    }
    return zfp_field_1d(ptr, type, n_elems);
}

inline size_t zfp_lossless_compress(const void* src, size_t n_elems, bool is_f64,
                                    const std::vector<uint32_t>& dims,
                                    std::vector<uint8_t>& out, int omp_threads = 0) {
    zfp_type zt = is_f64 ? zfp_type_double : zfp_type_float;
    zfp_field* field = make_zfp_field(const_cast<void*>(src), zt, dims, n_elems);
    zfp_stream* zfp = zfp_stream_open(nullptr);
    zfp_stream_set_reversible(zfp);
    if (omp_threads > 0) {
        if (!zfp_stream_set_omp_threads(zfp, (uint)omp_threads)) {
            zfp_stream_close(zfp);
            zfp_field_free(field);
            throw std::runtime_error("zfp_stream_set_omp_threads failed");
        }
    }
    size_t bufsize = zfp_stream_maximum_size(zfp, field) + 64;
    if (out.size() < bufsize) out.resize(bufsize);
    bitstream* bs = stream_open(out.data(), bufsize);
    zfp_stream_set_bit_stream(zfp, bs);
    zfp_stream_rewind(zfp);

    size_t hdr_bits = zfp_write_header(zfp, field, ZFP_HEADER_MAGIC | ZFP_HEADER_MODE);
    if (hdr_bits == 0) {
        stream_close(bs); zfp_stream_close(zfp); zfp_field_free(field);
        throw std::runtime_error("zfp_write_header failed");
    }
    size_t csz = zfp_compress(zfp, field);
    stream_close(bs);
    zfp_stream_close(zfp);
    zfp_field_free(field);
    if (csz == 0) throw std::runtime_error("zfp_compress failed");
    return csz;
}

inline void zfp_lossless_decompress(const uint8_t* comp, size_t comp_bytes,
                                    void* dst, size_t n_elems, bool is_f64,
                                    const std::vector<uint32_t>& dims) {
    zfp_type zt = is_f64 ? zfp_type_double : zfp_type_float;
    zfp_field* field = make_zfp_field(dst, zt, dims, n_elems);
    zfp_stream* zfp = zfp_stream_open(nullptr);
    // ZFP OpenMP decompression is not supported upstream; always use serial on decode.
    zfp_stream_set_execution(zfp, zfp_exec_serial);
    bitstream* bs = stream_open(const_cast<uint8_t*>(comp), comp_bytes);
    zfp_stream_set_bit_stream(zfp, bs);
    zfp_stream_rewind(zfp);
    if (!zfp_read_header(zfp, field, ZFP_HEADER_MAGIC | ZFP_HEADER_MODE)) {
        stream_close(bs); zfp_stream_close(zfp); zfp_field_free(field);
        throw std::runtime_error("zfp_read_header failed");
    }
    size_t dsz = zfp_decompress(zfp, field);
    stream_close(bs);
    zfp_stream_close(zfp);
    zfp_field_free(field);
    if (dsz == 0) throw std::runtime_error("zfp_decompress failed");
}

// ============================================================================
// 4. Chimp128 (official CWI publication C++ algorithm, 1024-element blocks)
// ============================================================================
// Wire format per stream:
//   [uint32_t total_elems]
//   repeated for ceil(total_elems / 1024) blocks:
//     [uint16_t n_blk][uint16_t flags_cnt][uint16_t lz_cnt][uint16_t pack_cnt][uint32_t data_bytes]
//     [flags bytes (flags_cnt)][lz bytes (lz_cnt)][packed u16 (pack_cnt*2)][data bytes (data_bytes)]
template <typename UT>
inline size_t chimp128_compress(const UT* src, size_t n_elems, std::vector<uint8_t>& out) {
    static_assert(std::is_same_v<UT, uint32_t> || std::is_same_v<UT, uint64_t>);
    constexpr size_t BLK = 1024;
    size_t max_out = 16 + n_elems * (sizeof(UT) + 4) + ((n_elems + BLK - 1) / BLK) * 512;
    if (out.size() < max_out) out.resize(max_out);

    std::vector<uint8_t> data_arr(BLK * sizeof(UT) + 256, 0);
    std::vector<uint8_t> lz_arr(BLK + 64, 0);
    std::vector<uint8_t> flags_arr(BLK + 64, 0);
    std::vector<uint16_t> pack_arr(BLK + 64, 0);

    uint8_t* wp = out.data();
    store_u32_le(wp, (uint32_t)n_elems);
    wp += 4;

    typename alp_bench::Chimp128Compression<UT, false>::State state;
    for (size_t off = 0; off < n_elems; off += BLK) {
        size_t cnt = std::min(BLK, n_elems - off);
        std::fill(lz_arr.begin(), lz_arr.end(), 0);
        std::fill(flags_arr.begin(), flags_arr.end(), 0);
        state.Reset();
        state.output.SetStream(data_arr.data());
        state.leading_zero_buffer.SetBuffer(lz_arr.data());
        state.flag_buffer.SetBuffer(flags_arr.data());
        state.packed_data_buffer.SetBuffer(pack_arr.data());

        for (size_t i = 0; i < cnt; ++i) {
            alp_bench::Chimp128Compression<UT, false>::Store(src[off + i], state);
        }
        state.Flush();
        state.output.Flush();

        uint16_t flag_bytes = (uint16_t)state.flag_buffer.BytesUsed();
        uint16_t lz_bytes = (uint16_t)(state.leading_zero_buffer.BlockCount() * 3u);
        uint16_t pack_cnt = (uint16_t)state.packed_data_buffer.index;
        uint32_t data_bytes = (uint32_t)state.output.BytesWritten();

        store_u16_le(wp, (uint16_t)cnt); wp += 2;
        store_u16_le(wp, flag_bytes); wp += 2;
        store_u16_le(wp, lz_bytes); wp += 2;
        store_u16_le(wp, pack_cnt); wp += 2;
        store_u32_le(wp, data_bytes); wp += 4;

        if (flag_bytes) { std::memcpy(wp, flags_arr.data(), flag_bytes); wp += flag_bytes; }
        if (lz_bytes) { std::memcpy(wp, lz_arr.data(), lz_bytes); wp += lz_bytes; }
        if (pack_cnt) { std::memcpy(wp, pack_arr.data(), pack_cnt * 2u); wp += pack_cnt * 2u; }
        if (data_bytes) { std::memcpy(wp, data_arr.data(), data_bytes); wp += data_bytes; }
    }
    return (size_t)(wp - out.data());
}

template <typename UT>
inline void chimp128_decompress(const uint8_t* comp, size_t comp_bytes, UT* dst, size_t n_elems) {
    static_assert(std::is_same_v<UT, uint32_t> || std::is_same_v<UT, uint64_t>);
    if (comp_bytes < 4) throw std::runtime_error("chimp128 stream too short");
    uint32_t hdr_elems = load_u32_le(comp);
    if (hdr_elems != n_elems) throw std::runtime_error("chimp128 n_elems mismatch");
    const uint8_t* rp = comp + 4;
    const uint8_t* end = comp + comp_bytes;

    constexpr size_t BLK = 1024;
    constexpr uint8_t FULL_BITS = (uint8_t)(sizeof(UT) * 8);

    // Padded scratch buffers so Unpack/Load<uint32_t>/BitReader never read out of bounds under ASan
    std::vector<uint8_t> flag_buf(BLK + 64, 0);
    std::vector<uint8_t> lz_buf(BLK + 64, 0);
    std::vector<uint8_t> data_buf(BLK * sizeof(UT) + 256, 0);
    std::vector<alp_bench::ChimpConstants::Flags> flags_unpacked(BLK + 64);
    std::vector<uint8_t> lz_unpacked(BLK + 64);
    std::vector<alp_bench::UnpackedData> packed_unpacked(BLK + 64);

    alp_bench::Chimp128DecompressionState<UT> state;
    size_t out_pos = 0;
    while (out_pos < n_elems) {
        if (rp + 12 > end) throw std::runtime_error("chimp128 block header truncated");
        uint16_t cnt = load_u16_le(rp);
        uint16_t flag_bytes = load_u16_le(rp + 2);
        uint16_t lz_bytes = load_u16_le(rp + 4);
        uint16_t pack_cnt = load_u16_le(rp + 6);
        uint32_t data_bytes = load_u32_le(rp + 8);
        rp += 12;

        size_t need = (size_t)flag_bytes + lz_bytes + (size_t)pack_cnt * 2u + data_bytes;
        if (cnt == 0 || cnt > BLK || out_pos + cnt > n_elems || rp + need > end) {
            throw std::runtime_error("chimp128 block payload invalid/truncated");
        }

        const uint8_t* flags_src = rp; rp += flag_bytes;
        const uint8_t* lz_src = rp; rp += lz_bytes;
        const uint8_t* pack_src = rp; rp += (size_t)pack_cnt * 2u;
        const uint8_t* data_src = rp; rp += data_bytes;

        if (flag_bytes) {
            std::memcpy(flag_buf.data(), flags_src, flag_bytes);
            std::memset(flag_buf.data() + flag_bytes, 0, 16);
        }
        if (lz_bytes) {
            std::memcpy(lz_buf.data(), lz_src, lz_bytes);
            std::memset(lz_buf.data() + lz_bytes, 0, 16);
        }
        if (data_bytes) {
            std::memcpy(data_buf.data(), data_src, data_bytes);
            std::memset(data_buf.data() + data_bytes, 0, 32);
        }

        // Unpack packed metadata if any (Pack stores significant_bits % FULL_BITS, so 0 means FULL_BITS)
        for (uint16_t k = 0; k < pack_cnt; ++k) {
            uint16_t raw = load_u16_le(pack_src + k * 2u);
            alp_bench::PackedDataUtils<UT>::Unpack(raw, packed_unpacked[k]);
            packed_unpacked[k].leading_zero =
                alp_bench::ChimpConstants::Decompression::LEADING_REPRESENTATION[packed_unpacked[k].leading_zero & 7];
            if (packed_unpacked[k].significant_bits == 0) {
                packed_unpacked[k].significant_bits = FULL_BITS;
            }
        }

        // First value is written raw without a flag (cnt - 1 flags total)
        alp_bench::FlagBuffer<false> fb;
        fb.SetBuffer(flag_buf.data());
        flags_unpacked[0] = alp_bench::ChimpConstants::Flags::VALUE_IDENTICAL; // unused for i==0
        size_t lz_needed = 0;
        for (size_t i = 1; i < cnt; ++i) {
            flags_unpacked[i] = (alp_bench::ChimpConstants::Flags)fb.Extract();
            if (flags_unpacked[i] == alp_bench::ChimpConstants::Flags::LEADING_ZERO_LOAD) {
                ++lz_needed;
            }
        }

        alp_bench::LeadingZeroBuffer<false> lzb;
        lzb.SetBuffer(lz_buf.data());
        for (size_t k = 0; k < lz_needed; ++k) {
            lz_unpacked[k] = alp_bench::ChimpConstants::Decompression::LEADING_REPRESENTATION[lzb.Extract()];
        }

        state.Reset();
        state.input.SetStream(data_buf.data());
        uint32_t lz_idx = 0;
        uint32_t pack_idx = 0;
        for (size_t i = 0; i < cnt; ++i) {
            dst[out_pos + i] = alp_bench::Chimp128Decompression<UT>::Load(
                flags_unpacked[i], lz_unpacked.data(), lz_idx,
                packed_unpacked.data(), pack_idx, state);
        }
        out_pos += cnt;
    }
}

// ============================================================================
// 5. Patas (official CWI/DuckDB C++ algorithm, 1024-element blocks)
// ============================================================================
// Wire format per stream:
//   [uint32_t total_elems]
//   repeated for ceil(total_elems / 1024) blocks:
//     [uint16_t n_blk][uint32_t data_bytes]
//     [packed u16 (n_blk * 2)][data bytes (data_bytes)]
template <typename UT>
inline size_t patas_compress(const UT* src, size_t n_elems, std::vector<uint8_t>& out) {
    static_assert(std::is_same_v<UT, uint32_t> || std::is_same_v<UT, uint64_t>);
    constexpr size_t BLK = 1024;
    size_t max_out = 16 + n_elems * (sizeof(UT) + 4) + ((n_elems + BLK - 1) / BLK) * 128;
    if (out.size() < max_out) out.resize(max_out);

    std::vector<uint8_t> data_arr(BLK * sizeof(UT) + 256, 0);
    std::vector<uint16_t> pack_arr(BLK + 64, 0);

    uint8_t* wp = out.data();
    store_u32_le(wp, (uint32_t)n_elems);
    wp += 4;

    alp_bench::patas::PatasCompressionState<UT, false> state;
    for (size_t off = 0; off < n_elems; off += BLK) {
        size_t cnt = std::min(BLK, n_elems - off);
        state.Reset();
        state.SetOutputBuffer(data_arr.data());
        state.packed_data_buffer.SetBuffer(pack_arr.data());
        for (size_t i = 0; i < cnt; ++i) {
            alp_bench::patas::PatasCompression<UT, false>::Store(src[off + i], state);
        }
        uint32_t data_bytes = (uint32_t)state.byte_writer.BytesWritten();
        store_u16_le(wp, (uint16_t)cnt); wp += 2;
        store_u32_le(wp, data_bytes); wp += 4;
        std::memcpy(wp, pack_arr.data(), cnt * 2u); wp += cnt * 2u;
        if (data_bytes) { std::memcpy(wp, data_arr.data(), data_bytes); wp += data_bytes; }
    }
    return (size_t)(wp - out.data());
}

template <typename UT>
inline void patas_decompress(const uint8_t* comp, size_t comp_bytes, UT* dst, size_t n_elems) {
    static_assert(std::is_same_v<UT, uint32_t> || std::is_same_v<UT, uint64_t>);
    if (comp_bytes < 4) throw std::runtime_error("patas stream too short");
    if (load_u32_le(comp) != n_elems) throw std::runtime_error("patas n_elems mismatch");
    const uint8_t* rp = comp + 4;
    const uint8_t* end = comp + comp_bytes;

    constexpr size_t BLK = 1024;
    std::vector<uint8_t> data_buf(BLK * sizeof(UT) + 256, 0);
    alp_bench::patas::PatasUnpackedValueStats stats[BLK];
    alp_bench::ByteReader reader;

    size_t out_pos = 0;
    while (out_pos < n_elems) {
        if (rp + 6 > end) throw std::runtime_error("patas block header truncated");
        uint16_t cnt = load_u16_le(rp);
        uint32_t data_bytes = load_u32_le(rp + 2);
        rp += 6;
        size_t need = (size_t)cnt * 2u + data_bytes;
        if (cnt == 0 || cnt > BLK || out_pos + cnt > n_elems || rp + need > end) {
            throw std::runtime_error("patas block payload truncated/invalid");
        }
        const uint8_t* pack_src = rp; rp += (size_t)cnt * 2u;
        const uint8_t* data_src = rp; rp += data_bytes;

        if (data_bytes) {
            std::memcpy(data_buf.data(), data_src, data_bytes);
            std::memset(data_buf.data() + data_bytes, 0, 32);
        }
        for (size_t i = 0; i < cnt; ++i) {
            alp_bench::UnpackedData ud{};
            alp_bench::PackedDataUtils<UT>::Unpack(load_u16_le(pack_src + i * 2u), ud);
            stats[i].significant_bytes = ud.leading_zero;
            stats[i].trailing_zeros = ud.significant_bits;
            stats[i].index_diff = ud.index;
            if (stats[i].significant_bytes > sizeof(UT)) {
                throw std::runtime_error("patas invalid significant_bytes");
            }
        }
        reader.SetStream(data_buf.data());
        // Follow official patas.cpp block decode: value[0] uses previous=0 (its unpacked index_diff==0),
        // subsequent values reference dst[out_pos + i - stats[i].index_diff]
        for (size_t i = 0; i < cnt; ++i) {
            UT prev = (i == 0 || stats[i].index_diff > i) ? UT(0) : dst[out_pos + i - stats[i].index_diff];
            dst[out_pos + i] = alp_bench::patas::PatasDecompression<UT>::DecompressValue(
                reader, stats[i].significant_bytes, stats[i].trailing_zeros, prev);
        }
        out_pos += cnt;
    }
}

// ============================================================================
// 6. Zstd Multi-threaded (ZSTD_c_nbWorkers) + BMI2 ASM decompress
// ============================================================================
inline size_t zstd_mt_compress(const uint8_t* src, size_t nbytes, std::vector<uint8_t>& out,
                               int level = 3, int nb_workers = 4) {
    size_t bound = ZSTD_compressBound(nbytes);
    if (out.size() < bound) out.resize(bound);
    ZSTD_CCtx* cctx = ZSTD_createCCtx();
    if (!cctx) throw std::runtime_error("ZSTD_createCCtx failed");
    ZSTD_CCtx_setParameter(cctx, ZSTD_c_compressionLevel, level);
    if (nb_workers > 1) {
        size_t r = ZSTD_CCtx_setParameter(cctx, ZSTD_c_nbWorkers, nb_workers);
        if (ZSTD_isError(r)) {
            ZSTD_freeCCtx(cctx);
            throw std::runtime_error(std::string("ZSTD_c_nbWorkers failed: ") + ZSTD_getErrorName(r));
        }
    }
    size_t csz = ZSTD_compress2(cctx, out.data(), bound, src, nbytes);
    ZSTD_freeCCtx(cctx);
    if (ZSTD_isError(csz)) throw std::runtime_error(std::string("ZSTD_compress2 failed: ") + ZSTD_getErrorName(csz));
    return csz;
}

inline void zstd_mt_decompress(const uint8_t* comp, size_t comp_bytes, uint8_t* dst, size_t orig_bytes) {
    size_t dsz = ZSTD_decompress(dst, orig_bytes, comp, comp_bytes);
    if (ZSTD_isError(dsz) || dsz != orig_bytes) {
        throw std::runtime_error("ZSTD_decompress failed");
    }
}

} // namespace tier1_baselines
