#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#define SPDP_CHUNK_SIZE (1u << 23) /* 8 MiB */
#define SPDP_MAX_TABLE_SIZE (1u << 18)

typedef unsigned char spdp_byte_t;
typedef unsigned int spdp_word_t;

static size_t spdp_compress_chunk(const spdp_byte_t level, const size_t length,
                                  const spdp_byte_t* in_src, spdp_byte_t* buf1,
                                  spdp_byte_t* buf2, unsigned int* lastpos) {
    memcpy(buf1, in_src, length);
    const spdp_word_t* in = (const spdp_word_t*)buf1;
    spdp_word_t* out = (spdp_word_t*)buf2;
    size_t len = length / sizeof(spdp_word_t);

    spdp_word_t prev2 = 0, prev1 = 0;
    size_t pos;
    for (pos = 0; pos < len; pos++) {
        spdp_word_t curr = in[pos];
        out[pos] = curr - prev2;
        prev2 = prev1;
        prev1 = curr;
    }
    for (pos = len * sizeof(spdp_word_t); pos < length; pos++) {
        buf2[pos] = buf1[pos];
    }

    spdp_byte_t prev = 0;
    size_t wpos = 0;
    for (size_t d = 0; d < 8; d++) {
        for (size_t rpos = d; rpos < length; rpos += 8) {
            spdp_byte_t curr = buf2[rpos];
            buf1[wpos] = (spdp_byte_t)(curr - prev);
            prev = curr;
            wpos++;
        }
    }

    size_t predtabsize = (size_t)1 << (level + 9);
    if (predtabsize > SPDP_MAX_TABLE_SIZE) predtabsize = SPDP_MAX_TABLE_SIZE;
    const size_t predtabsizem1 = predtabsize - 1;
    memset(lastpos, 0, predtabsize * sizeof(unsigned int));

    size_t rpos = 0;
    wpos = 0;
    unsigned int hist = 0;
    while (rpos < length) {
        spdp_byte_t val = buf1[rpos];
        unsigned int lpos = lastpos[hist];
        if (lpos >= 6) {
            if ((buf1[lpos - 6] == buf1[rpos - 6]) && (buf1[lpos - 5] == buf1[rpos - 5]) &&
                (buf1[lpos - 4] == buf1[rpos - 4]) && (buf1[lpos - 3] == buf1[rpos - 3]) &&
                (buf1[lpos - 2] == buf1[rpos - 2]) && (buf1[lpos - 1] == buf1[rpos - 1])) {
                spdp_byte_t cnt = 0;
                while ((val == buf1[lpos]) && (cnt < 255) && (rpos < (length - 1))) {
                    lastpos[hist] = (unsigned int)rpos;
                    hist = ((hist << 2) ^ val) & (unsigned int)predtabsizem1;
                    rpos++;
                    lpos++;
                    cnt++;
                    val = buf1[rpos];
                }
                buf2[wpos++] = cnt;
            }
        }
        buf2[wpos++] = val;
        lastpos[hist] = (unsigned int)rpos;
        hist = ((hist << 2) ^ val) & (unsigned int)predtabsizem1;
        rpos++;
    }
    return wpos;
}

static void spdp_decompress_chunk(const spdp_byte_t level, const size_t length,
                                  const spdp_byte_t* buf2, spdp_byte_t* buf1,
                                  spdp_byte_t* dst_out, unsigned int* lastpos) {
    unsigned int predtabsize = 1u << (level + 9);
    if (predtabsize > SPDP_MAX_TABLE_SIZE) predtabsize = SPDP_MAX_TABLE_SIZE;
    const unsigned int predtabsizem1 = predtabsize - 1;
    memset(lastpos, 0, predtabsize * sizeof(unsigned int));

    size_t rpos = 0, wpos = 0;
    unsigned int hist = 0;
    while (rpos < length) {
        unsigned int lpos = lastpos[hist];
        if (lpos >= 6) {
            if ((buf1[lpos - 6] == buf1[wpos - 6]) && (buf1[lpos - 5] == buf1[wpos - 5]) &&
                (buf1[lpos - 4] == buf1[wpos - 4]) && (buf1[lpos - 3] == buf1[wpos - 3]) &&
                (buf1[lpos - 2] == buf1[wpos - 2]) && (buf1[lpos - 1] == buf1[wpos - 1])) {
                spdp_byte_t cnt = buf2[rpos++];
                for (spdp_byte_t j = 0; j < cnt; j++) {
                    spdp_byte_t val = buf1[wpos] = buf1[lpos];
                    lastpos[hist] = (unsigned int)wpos;
                    hist = ((hist << 2) ^ val) & predtabsizem1;
                    wpos++;
                    lpos++;
                }
            }
        }
        spdp_byte_t val = buf1[wpos] = buf2[rpos];
        lastpos[hist] = (unsigned int)wpos;
        hist = ((hist << 2) ^ val) & predtabsizem1;
        wpos++;
        rpos++;
    }
    const size_t usize = wpos;

    spdp_byte_t val = 0;
    rpos = 0;
    spdp_byte_t* tmp2 = dst_out;
    for (size_t d = 0; d < 8; d++) {
        for (size_t wp = d; wp < usize; wp += 8) {
            val = (spdp_byte_t)(val + buf1[rpos++]);
            tmp2[wp] = val;
        }
    }

    const spdp_word_t* in = (const spdp_word_t*)tmp2;
    spdp_word_t* out = (spdp_word_t*)buf1;
    const size_t len = usize / sizeof(spdp_word_t);
    spdp_word_t prev2 = 0, prev1 = 0;
    size_t pos;
    for (pos = 0; pos < len; pos++) {
        spdp_word_t curr = in[pos] + prev2;
        out[pos] = curr;
        prev2 = prev1;
        prev1 = curr;
    }
    for (pos = len * sizeof(spdp_word_t); pos < usize; pos++) {
        buf1[pos] = tmp2[pos];
    }
    memcpy(dst_out, buf1, usize);
}

size_t spdp_compress_mem(const uint8_t* src, size_t nbytes, uint8_t* dst, int level) {
    if (level < 0) level = 0;
    if (level > 9) level = 9;
    spdp_byte_t* buf1 = (spdp_byte_t*)malloc(SPDP_CHUNK_SIZE * 2 + 16);
    spdp_byte_t* buf2 = (spdp_byte_t*)malloc(SPDP_CHUNK_SIZE * 2 + 16);
    unsigned int* lastpos = (unsigned int*)malloc(SPDP_MAX_TABLE_SIZE * sizeof(unsigned int));

    size_t pos = 0;
    dst[pos++] = (uint8_t)level;
    size_t off = 0;
    while (off < nbytes) {
        uint32_t clen = (uint32_t)((nbytes - off < SPDP_CHUNK_SIZE) ? (nbytes - off) : SPDP_CHUNK_SIZE);
        uint32_t csize = (uint32_t)spdp_compress_chunk((spdp_byte_t)level, clen, src + off, buf1, buf2, lastpos);
        memcpy(dst + pos, &clen, 4); pos += 4;
        memcpy(dst + pos, &csize, 4); pos += 4;
        memcpy(dst + pos, buf2, csize); pos += csize;
        off += clen;
    }
    free(buf1); free(buf2); free(lastpos);
    return pos;
}

int spdp_decompress_mem(const uint8_t* src, size_t comp_bytes, uint8_t* dst, size_t orig_bytes) {
    if (comp_bytes < 1) return -1;
    spdp_byte_t level = src[0];
    if (level > 9) return -2;
    spdp_byte_t* buf1 = (spdp_byte_t*)malloc(SPDP_CHUNK_SIZE * 2 + 16);
    unsigned int* lastpos = (unsigned int*)malloc(SPDP_MAX_TABLE_SIZE * sizeof(unsigned int));

    size_t pos = 1, off = 0;
    while (off < orig_bytes && pos + 8 <= comp_bytes) {
        uint32_t clen = 0, csize = 0;
        memcpy(&clen, src + pos, 4); pos += 4;
        memcpy(&csize, src + pos, 4); pos += 4;
        if (pos + csize > comp_bytes || off + clen > orig_bytes) {
            free(buf1); free(lastpos); return -3;
        }
        spdp_decompress_chunk(level, csize, src + pos, buf1, dst + off, lastpos);
        pos += csize;
        off += clen;
    }
    free(buf1); free(lastpos);
    return (off == orig_bytes) ? 0 : -4;
}
