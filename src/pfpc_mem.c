#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#define PFPC_BUFSIZE (8u * 1024u * 1024u)
#define PFPC_MAX_ELEMS_PER_BLK (PFPC_BUFSIZE / 8u) /* 1,048,576 doubles */
#define PFPC_PREDSIZEM1 ((1 << 16) - 1)
#define PFPC_CHUNKSIZE 2048

#define HLSHIFT 6
#define HRSHIFT 48
#define DLSHIFT 2
#define DRSHIFT 40

typedef unsigned long long pfpc_ull;

static const pfpc_ull pfpc_mask[8] = {
    0x0000000000000000ULL,
    0x00000000000000ffULL,
    0x000000000000ffffULL,
    0x0000000000ffffffULL,
    0x000000ffffffffffULL,
    0x0000ffffffffffffULL,
    0x00ffffffffffffffULL,
    0xffffffffffffffffULL
};

static int pfpc_compress_block(int chunksize, int end, const pfpc_ull* restrict ibuf,
                               unsigned char* restrict obuf, int predsizem1,
                               pfpc_ull* restrict fcm, pfpc_ull* restrict dfcm) {
    memset(fcm, 0, (size_t)(predsizem1 + 1) * sizeof(pfpc_ull));
    memset(dfcm, 0, (size_t)(predsizem1 + 1) * sizeof(pfpc_ull));

    int out = ((((end + 1) >> 1) + 4) + 7) & -8;
    *((pfpc_ull*)&obuf[out & -8]) = 0;

    int hash = 0, dhash = 0;
    pfpc_ull lastval = 0, pred1 = 0, pred2 = 0;
    int save = 0, o = 8, offset = 0;

    while (offset < end) {
        int lim = chunksize;
        if (lim > (end - offset)) lim = end - offset;
        for (int i = 0; i < lim; i++) {
            pfpc_ull val = ibuf[offset + i];
            pfpc_ull xor1 = val ^ pred1;
            fcm[hash] = val;
            hash = (int)(((hash << HLSHIFT) ^ (val >> HRSHIFT)) & predsizem1);
            pred1 = fcm[hash];

            pfpc_ull stride = val - lastval;
            pfpc_ull xor2 = val ^ (lastval + pred2);
            lastval = val;
            dfcm[dhash] = stride;
            dhash = (int)(((dhash << DLSHIFT) ^ (stride >> DRSHIFT)) & predsizem1);
            pred2 = dfcm[dhash];

            int code = 0;
            if (xor1 > xor2) {
                code = 0x8;
                xor1 = xor2;
            }
            int bcode = 7;
            if (0 == (xor1 >> 56)) bcode = 6;
            if (0 == (xor1 >> 48)) bcode = 5;
            if (0 == (xor1 >> 40)) bcode = 4;
            if (0 == (xor1 >> 24)) bcode = 3;
            if (0 == (xor1 >> 16)) bcode = 2;
            if (0 == (xor1 >> 8))  bcode = 1;
            if (0 == xor1)         bcode = 0;

            *((pfpc_ull*)&obuf[out & -8]) |= xor1 << ((out & 0x7) << 3);
            *((pfpc_ull*)&obuf[(out & -8) + 8]) = (xor1 >> (63 - ((out & 0x7) << 3))) >> 1;

            code |= bcode;
            out += bcode + (bcode >> 2);
            obuf[o >> 1] = (unsigned char)(save | code);
            save = code << 4;
            o++;
        }
        offset += chunksize;
    }
    if (0 != (o & 1)) {
        obuf[o >> 1] = (unsigned char)save;
    }
    return out;
}

static void pfpc_decompress_block(int chunksize, int end, const unsigned char* restrict ibuf,
                                  pfpc_ull* restrict obuf, int predsizem1,
                                  pfpc_ull* restrict fcm, pfpc_ull* restrict dfcm) {
    memset(fcm, 0, (size_t)(predsizem1 + 1) * sizeof(pfpc_ull));
    memset(dfcm, 0, (size_t)(predsizem1 + 1) * sizeof(pfpc_ull));

    int hash = 0, dhash = 0;
    pfpc_ull lastval = 0, pred1 = 0, pred2 = 0;
    int in = ((((end + 1) >> 1) + 4) + 7) & -8;
    int i = 8, alt = 4, offset = 0;

    while (offset < end) {
        int lim = chunksize;
        if (lim > (end - offset)) lim = end - offset;
        for (int o = 0; o < lim; o++) {
            int bcode = ibuf[i >> 1] >> alt;
            i++;
            alt ^= 4;

            pfpc_ull val = *((const pfpc_ull*)&ibuf[in & -8]);
            pfpc_ull next = *((const pfpc_ull*)&ibuf[(in & -8) + 8]);
            int tmp = (in & 0x7) << 3;
            val >>= tmp;
            next <<= 63 - tmp;
            val |= next + next;

            if (0 != (bcode & 0x8)) pred1 = pred2;
            bcode &= 0x7;
            val &= pfpc_mask[bcode];
            in += bcode + (bcode >> 2);
            val ^= pred1;

            fcm[hash] = val;
            hash = (int)(((hash << HLSHIFT) ^ (val >> HRSHIFT)) & predsizem1);
            pred1 = fcm[hash];

            pfpc_ull stride = val - lastval;
            dfcm[dhash] = stride;
            dhash = (int)(((dhash << DLSHIFT) ^ (stride >> DRSHIFT)) & predsizem1);
            pred2 = val + dfcm[dhash];
            lastval = val;

            obuf[offset + o] = val;
        }
        offset += chunksize;
    }
}

size_t pfpc_compress_mem_f64(const double* src, size_t n_elems, uint8_t* dst) {
    pfpc_ull* fcm = (pfpc_ull*)malloc((PFPC_PREDSIZEM1 + 1) * sizeof(pfpc_ull));
    pfpc_ull* dfcm = (pfpc_ull*)malloc((PFPC_PREDSIZEM1 + 1) * sizeof(pfpc_ull));
    unsigned char* tmp = (unsigned char*)malloc(PFPC_MAX_ELEMS_PER_BLK * 9 + 64);

    const pfpc_ull* uin = (const pfpc_ull*)src;
    size_t pos = 0, off = 0;
    while (off < n_elems) {
        int cnt = (int)((n_elems - off < PFPC_MAX_ELEMS_PER_BLK) ? (n_elems - off) : PFPC_MAX_ELEMS_PER_BLK);
        int cbytes = pfpc_compress_block(PFPC_CHUNKSIZE, cnt, uin + off, tmp, PFPC_PREDSIZEM1, fcm, dfcm);
        uint32_t u_cnt = (uint32_t)cnt;
        uint32_t u_cb = (uint32_t)cbytes;
        memcpy(dst + pos, &u_cnt, 4); pos += 4;
        memcpy(dst + pos, &u_cb, 4); pos += 4;
        memcpy(dst + pos, tmp, (size_t)cbytes); pos += (size_t)cbytes;
        off += (size_t)cnt;
    }
    free(fcm); free(dfcm); free(tmp);
    return pos;
}

int pfpc_decompress_mem_f64(const uint8_t* src, size_t comp_bytes, double* dst, size_t orig_elems) {
    pfpc_ull* fcm = (pfpc_ull*)malloc((PFPC_PREDSIZEM1 + 1) * sizeof(pfpc_ull));
    pfpc_ull* dfcm = (pfpc_ull*)malloc((PFPC_PREDSIZEM1 + 1) * sizeof(pfpc_ull));
    unsigned char* aligned_in = (unsigned char*)malloc(PFPC_MAX_ELEMS_PER_BLK * 9 + 64);

    pfpc_ull* uout = (pfpc_ull*)dst;
    size_t pos = 0, off = 0;
    while (off < orig_elems && pos + 8 <= comp_bytes) {
        uint32_t cnt = 0, cb = 0;
        memcpy(&cnt, src + pos, 4); pos += 4;
        memcpy(&cb, src + pos, 4); pos += 4;
        if (pos + cb > comp_bytes || off + cnt > orig_elems) {
            free(fcm); free(dfcm); free(aligned_in); return -1;
        }
        memcpy(aligned_in, src + pos, cb);
        memset(aligned_in + cb, 0, 32);
        pfpc_decompress_block(PFPC_CHUNKSIZE, (int)cnt, aligned_in, uout + off, PFPC_PREDSIZEM1, fcm, dfcm);
        pos += cb;
        off += cnt;
    }
    free(fcm); free(dfcm); free(aligned_in);
    return (off == orig_elems) ? 0 : -2;
}
