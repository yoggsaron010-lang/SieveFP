static inline void st_u32(uint8_t* p, uint32_t v) { std::memcpy(p, &v, 4); }
static inline void st_u64(uint8_t* p, uint64_t v) { std::memcpy(p, &v, 8); }
static inline uint64_t ld_u64(const uint8_t* p) { uint64_t v; std::memcpy(&v, p, 8); return v; }

struct DsSpec {
    std::string name;
    std::string dtype;
    std::string rel_path;
    std::vector<uint32_t> dims;
};

static inline void byte_split_f32(const uint8_t* src, uint8_t* dst, size_t n_elems) {
    uint8_t* d0 = dst, *d1 = dst + n_elems, *d2 = dst + 2 * n_elems, *d3 = dst + 3 * n_elems;
    size_t i = 0;
    const __m256i shuf = _mm256_setr_epi8(
        0, 4, 8, 12,  1, 5, 9, 13,  2, 6, 10, 14,  3, 7, 11, 15,
        0, 4, 8, 12,  1, 5, 9, 13,  2, 6, 10, 14,  3, 7, 11, 15);
    for (; i + 8 <= n_elems; i += 8) {
        __m256i v = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + i * 4));
        __m256i t = _mm256_shuffle_epi8(v, shuf);
        uint32_t lo0 = (uint32_t)_mm256_extract_epi32(t, 0), hi0 = (uint32_t)_mm256_extract_epi32(t, 4);
        uint32_t lo1 = (uint32_t)_mm256_extract_epi32(t, 1), hi1 = (uint32_t)_mm256_extract_epi32(t, 5);
        uint32_t lo2 = (uint32_t)_mm256_extract_epi32(t, 2), hi2 = (uint32_t)_mm256_extract_epi32(t, 6);
        uint32_t lo3 = (uint32_t)_mm256_extract_epi32(t, 3), hi3 = (uint32_t)_mm256_extract_epi32(t, 7);
        uint64_t p0 = ((uint64_t)hi0 << 32) | lo0, p1 = ((uint64_t)hi1 << 32) | lo1;
        uint64_t p2 = ((uint64_t)hi2 << 32) | lo2, p3 = ((uint64_t)hi3 << 32) | lo3;
        std::memcpy(d0 + i, &p0, 8); std::memcpy(d1 + i, &p1, 8);
        std::memcpy(d2 + i, &p2, 8); std::memcpy(d3 + i, &p3, 8);
    }
    for (; i < n_elems; ++i) {
        d0[i] = src[i * 4 + 0]; d1[i] = src[i * 4 + 1]; d2[i] = src[i * 4 + 2]; d3[i] = src[i * 4 + 3];
    }
}

static inline void byte_unsplit_f32(const uint8_t* src, uint8_t* dst, size_t n_elems) {
    const uint8_t* s0 = src, *s1 = src + n_elems, *s2 = src + 2 * n_elems, *s3 = src + 3 * n_elems;
    size_t i = 0;
    for (; i + 16 <= n_elems; i += 16) {
        __m128i b0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(s0 + i));
        __m128i b1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(s1 + i));
        __m128i b2 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(s2 + i));
        __m128i b3 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(s3 + i));
        __m128i u01_l = _mm_unpacklo_epi8(b0, b1), u01_h = _mm_unpackhi_epi8(b0, b1);
        __m128i u23_l = _mm_unpacklo_epi8(b2, b3), u23_h = _mm_unpackhi_epi8(b2, b3);
        _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + i * 4 + 0),  _mm_unpacklo_epi16(u01_l, u23_l));
        _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + i * 4 + 16), _mm_unpackhi_epi16(u01_l, u23_l));
        _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + i * 4 + 32), _mm_unpacklo_epi16(u01_h, u23_h));
        _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + i * 4 + 48), _mm_unpackhi_epi16(u01_h, u23_h));
    }
    for (; i < n_elems; ++i) {
        dst[i * 4 + 0] = s0[i]; dst[i * 4 + 1] = s1[i]; dst[i * 4 + 2] = s2[i]; dst[i * 4 + 3] = s3[i];
    }
}

static inline void byte_split_f64(const uint8_t* src, uint8_t* dst, size_t n_elems) {
    uint8_t* d[8];
    for (int k = 0; k < 8; ++k) d[k] = dst + (size_t)k * n_elems;
    for (size_t i = 0; i < n_elems; ++i) {
        uint64_t v; std::memcpy(&v, src + i * 8, 8);
        d[0][i] = (uint8_t)(v);       d[1][i] = (uint8_t)(v >> 8);
        d[2][i] = (uint8_t)(v >> 16); d[3][i] = (uint8_t)(v >> 24);
        d[4][i] = (uint8_t)(v >> 32); d[5][i] = (uint8_t)(v >> 40);
        d[6][i] = (uint8_t)(v >> 48); d[7][i] = (uint8_t)(v >> 56);
    }
}

static inline void byte_unsplit_f64(const uint8_t* src, uint8_t* dst, size_t n_elems) {
    const uint8_t* s[8];
    for (int k = 0; k < 8; ++k) s[k] = src + (size_t)k * n_elems;
    size_t i = 0;
    for (; i + 16 <= n_elems; i += 16) {
        __m128i b0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(s[0] + i));
        __m128i b1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(s[1] + i));
        __m128i b2 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(s[2] + i));
        __m128i b3 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(s[3] + i));
        __m128i b4 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(s[4] + i));
        __m128i b5 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(s[5] + i));
        __m128i b6 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(s[6] + i));
        __m128i b7 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(s[7] + i));
        __m128i u01_l = _mm_unpacklo_epi8(b0, b1), u01_h = _mm_unpackhi_epi8(b0, b1);
        __m128i u23_l = _mm_unpacklo_epi8(b2, b3), u23_h = _mm_unpackhi_epi8(b2, b3);
        __m128i u45_l = _mm_unpacklo_epi8(b4, b5), u45_h = _mm_unpackhi_epi8(b4, b5);
        __m128i u67_l = _mm_unpacklo_epi8(b6, b7), u67_h = _mm_unpackhi_epi8(b6, b7);
        __m128i q0 = _mm_unpacklo_epi16(u01_l, u23_l), q1 = _mm_unpackhi_epi16(u01_l, u23_l);
        __m128i q2 = _mm_unpacklo_epi16(u01_h, u23_h), q3 = _mm_unpackhi_epi16(u01_h, u23_h);
        __m128i r0 = _mm_unpacklo_epi16(u45_l, u67_l), r1 = _mm_unpackhi_epi16(u45_l, u67_l);
        __m128i r2 = _mm_unpacklo_epi16(u45_h, u67_h), r3 = _mm_unpackhi_epi16(u45_h, u67_h);
        _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + i * 8 + 0),   _mm_unpacklo_epi32(q0, r0));
        _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + i * 8 + 16),  _mm_unpackhi_epi32(q0, r0));
        _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + i * 8 + 32),  _mm_unpacklo_epi32(q1, r1));
        _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + i * 8 + 48),  _mm_unpackhi_epi32(q1, r1));
        _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + i * 8 + 64),  _mm_unpacklo_epi32(q2, r2));
        _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + i * 8 + 80),  _mm_unpackhi_epi32(q2, r2));
        _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + i * 8 + 96),  _mm_unpacklo_epi32(q3, r3));
        _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + i * 8 + 112), _mm_unpackhi_epi32(q3, r3));
    }
    for (; i < n_elems; ++i) {
        uint64_t v = ((uint64_t)s[0][i]) | ((uint64_t)s[1][i] << 8) | ((uint64_t)s[2][i] << 16) | ((uint64_t)s[3][i] << 24)
                   | ((uint64_t)s[4][i] << 32) | ((uint64_t)s[5][i] << 40) | ((uint64_t)s[6][i] << 48) | ((uint64_t)s[7][i] << 56);
        std::memcpy(dst + i * 8, &v, 8);
    }
}

// Unified Complete Framed Chunked BS+Zstd3-MT (with SIMD unsplit + 8B offset index + RAW fallback)
static size_t bs_zstd_mt_compress(const uint8_t* src, size_t nbytes, const DsSpec& ds, bool is_f32,
                                  bool do_bs, size_t chunk_bytes, int level, int threads,
                                  std::vector<uint8_t>& out) {
    size_t esz = is_f32 ? 4 : 8;
    size_t n_elems = nbytes / esz;
    size_t n_chunks = (nbytes + chunk_bytes - 1) / chunk_bytes;
    uint8_t ndims = (uint8_t)std::clamp<size_t>(ds.dims.size(), 1, 3);
    size_t hdr_sz = 16 + size_t(ndims) * 4;
    size_t foot_sz = (n_chunks + 1) * 8 + 12;

    std::vector<std::vector<uint8_t>> blobs(n_chunks);
    int nt = (int)std::min<size_t>(size_t(std::max(1, threads)), n_chunks);
#pragma omp parallel num_threads(nt)
    {
        ZSTD_CCtx* cctx = ZSTD_createCCtx();
        std::vector<uint8_t> split_buf(do_bs ? chunk_bytes : 1);
        std::vector<uint8_t> zbuf(1 + ZSTD_compressBound(chunk_bytes));
#pragma omp for schedule(dynamic, 1)
        for (ptrdiff_t ci = 0; ci < (ptrdiff_t)n_chunks; ++ci) {
            size_t c = (size_t)ci;
            size_t off = c * chunk_bytes;
            size_t clen = std::min(chunk_bytes, nbytes - off);
            const uint8_t* in_p = src + off;
            if (do_bs) {
                if (is_f32) byte_split_f32(src + off, split_buf.data(), clen / 4);
                else byte_split_f64(src + off, split_buf.data(), clen / 8);
                in_p = split_buf.data();
            }
            size_t csz = ZSTD_compressCCtx(cctx, zbuf.data() + 1, ZSTD_compressBound(clen), in_p, clen, level);
            if (ZSTD_isError(csz)) { std::cerr << "ZSTD MT compress err\n"; std::exit(1); }
            if (csz < clen) {
                zbuf[0] = 1;
                blobs[c].assign(zbuf.data(), zbuf.data() + 1 + csz);
            } else {
                zbuf[0] = 0;
                std::memcpy(zbuf.data() + 1, src + off, clen);
                blobs[c].assign(zbuf.data(), zbuf.data() + 1 + clen);
            }
        }
        ZSTD_freeCCtx(cctx);
    }

    size_t payload = 0;
    for (const auto& b : blobs) payload += b.size();
    size_t total = hdr_sz + payload + foot_sz;
    if (out.size() < total) out.resize(total);
    uint8_t* p = out.data();
    std::memcpy(p, do_bs ? "BSMT" : "ZSMT", 4);
    p[4] = is_f32 ? 0 : 1; p[5] = ndims; p[6] = 0; p[7] = 0;
    st_u64(p + 8, uint64_t(n_elems));
    for (uint8_t d = 0; d < ndims; ++d) st_u32(p + 16 + size_t(d) * 4, d < ds.dims.size() ? ds.dims[d] : 1u);

    std::vector<uint64_t> offsets(n_chunks + 1);
    size_t pos = hdr_sz;
    for (size_t c = 0; c < n_chunks; ++c) {
        offsets[c] = pos;
        std::memcpy(p + pos, blobs[c].data(), blobs[c].size());
        pos += blobs[c].size();
    }
    offsets[n_chunks] = pos;
    std::memcpy(p + pos, offsets.data(), offsets.size() * 8); pos += offsets.size() * 8;
    st_u64(p + pos, uint64_t(n_chunks)); pos += 8;
    std::memcpy(p + pos, "FRIX", 4); pos += 4;
    return pos;
}

static void bs_zstd_mt_decompress(const uint8_t* comp, size_t comp_bytes, uint8_t* dst, size_t nbytes,
                                  bool is_f32, bool do_bs, size_t chunk_bytes, int threads) {
    size_t n_chunks = (size_t)ld_u64(comp + comp_bytes - 12);
    const uint8_t* offs = comp + comp_bytes - 12 - (n_chunks + 1) * 8;
    int nt = (int)std::min<size_t>(size_t(std::max(1, threads)), n_chunks);
#pragma omp parallel num_threads(nt)
    {
        ZSTD_DCtx* dctx = ZSTD_createDCtx();
        std::vector<uint8_t> split_buf(do_bs ? chunk_bytes : 1);
#pragma omp for schedule(dynamic, 1)
        for (ptrdiff_t ci = 0; ci < (ptrdiff_t)n_chunks; ++ci) {
            size_t c = (size_t)ci;
            size_t off = c * chunk_bytes;
            size_t clen = std::min(chunk_bytes, nbytes - off);
            uint64_t b0 = ld_u64(offs + c * 8), b1 = ld_u64(offs + (c + 1) * 8);
            if (comp[b0] == 0) {
                std::memcpy(dst + off, comp + b0 + 1, clen);
            } else {
                uint8_t* target = do_bs ? split_buf.data() : (dst + off);
                size_t r = ZSTD_decompressDCtx(dctx, target, clen, comp + b0 + 1, (size_t)(b1 - b0 - 1));
                if (ZSTD_isError(r) || r != clen) { std::cerr << "ZSTD MT dec err\n"; std::exit(1); }
                if (do_bs) {
                    if (is_f32) byte_unsplit_f32(split_buf.data(), dst + off, clen / 4);
                    else byte_unsplit_f64(split_buf.data(), dst + off, clen / 8);
                }
            }
        }
        ZSTD_freeDCtx(dctx);
    }
}

