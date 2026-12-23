#include <algorithm>
#include <chrono>
#include <cstring>
#include <fstream>
#include <iostream>
#include <random>
#include <vector>
#include <immintrin.h>
#include <omp.h>
#include <zstd.h>

using Bytes = std::vector<uint8_t>;
using Clock = std::chrono::steady_clock;
static double us() {
    return std::chrono::duration<double, std::micro>(Clock::now().time_since_epoch()).count();
}
struct alignas(64) Load {
    size_t blocks = 0, bytes = 0;
    double finish = 0;
};
static Load load[64];
static double epoch;
static void check(bool ok) { if (!ok) std::abort(); }
// INSERT_SERVER_FUNCTIONS

static void report(int threads, double elapsed) {
    std::cout << "load " << elapsed;
    for (int i = 0; i < threads; ++i) {
        auto s = load[i];
        std::cout << ' ' << s.blocks << ' ' << s.bytes << ' ' << s.finish;
        load[i] = {};
    }
    std::cout << '\n';
}
static void points(const Bytes& src, const Bytes& frame, size_t size, size_t width, size_t chunk) {
    ZSTD_DCtx* ctx = ZSTD_createDCtx();
    Bytes tmp(chunk), raw(chunk), result(width);
    std::mt19937_64 gen(20261114);
    std::uniform_int_distribution<size_t> pos(0,src.size()/width-1);
    for (int i=-32; i<512; ++i) {
        size_t p=pos(gen), payload, meta, blocks;
        double t=us();
        bs_zstd_range_query(frame.data(),size,src.size(),width==4,chunk,p,1,
                            result.data(),ctx,tmp,raw,payload,meta,blocks);
        double elapsed=us()-t;
        check(blocks==1 && meta==16 && !memcmp(src.data()+p*width,result.data(),width));
        if (i>=0) std::cout << "point " << elapsed << ' ' << payload << '\n';
    }
    ZSTD_freeDCtx(ctx);
}
int main(int argc, char** argv) {
    check(argc>=5);
    omp_set_dynamic(0);
    std::cout.precision(16);
    std::cout << "zstd " << ZSTD_versionString() << '\n';
    auto src=read_bin(argv[1]);
    size_t width=std::stoul(argv[2]);
    int mt=std::stoi(argv[3]);
    check(mt>1 && mt<=64);
    DsSpec ds;
    for(int i=4;i<argc;++i) ds.dims.push_back(std::stoul(argv[i]));
    Bytes out(src.size());
    std::vector<int> sizes={2,4,8,16,32,64};
    std::mt19937 rng(20261114);
    std::shuffle(sizes.begin(),sizes.end(),rng);
    for (int k:sizes) {
        size_t chunk=k*1024*width, blocks=(src.size()+chunk-1)/chunk;
        Bytes frame, ref;
        check(blocks>=size_t(mt));
        std::cout << "case " << k << ' ' << blocks << '\n';
        std::vector<int> teams={1,mt};
        std::shuffle(teams.begin(),teams.end(),rng);
        for (int nt:teams) {
            for (int rep=-1;rep<3;++rep) {
                double a=us();
                auto n=bs_zstd_mt_compress(src.data(),src.size(),ds,width==4,true,chunk,3,nt,frame);
                double b=us();
                bs_zstd_mt_decompress(frame.data(),n,out.data(),out.size(),width==4,true,chunk,nt);
                double c=us();
                check(src==out);
                if (ref.empty()) ref=frame;
                check(n==ref.size() && ref==frame);
                if (rep>=0) std::cout << "time " << nt << ' ' << n << ' ' << b-a << ' ' << c-b << '\n';
            }
        }
        for (int rep=0;rep<3;++rep) {
            epoch=us();
            size_t n=profile_compress(src.data(),src.size(),ds,width==4,true,chunk,3,mt,frame);
            report(mt,us()-epoch);
            epoch=us();
            profile_decompress(frame.data(),n,out.data(),out.size(),width==4,true,chunk,mt);
            report(mt,us()-epoch);
            check(n==ref.size() && ref==frame && src==out);
        }
        points(src,ref,ref.size(),width,chunk);
    }
}
