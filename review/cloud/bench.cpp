// One job per process. Read, materialization, verification, fingerprint and RSS are untimed.
#include <algorithm>
#include <cassert>
#include <chrono>
#include <cstdlib>
#include <cmath>
#include <type_traits>
#include <memory>
#include <limits>
#include <utility>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <iostream>
#include <iomanip>
#include <stdexcept>
#include <string>
#include <vector>
#include <omp.h>
#include <immintrin.h>
#ifdef _WIN32
#define NOMINMAX
#include <windows.h>
#include <psapi.h>
#else
#include <sys/resource.h>
#endif
#define XXH_INLINE_ALL
#include "xxhash.h"
using Bytes = std::vector<uint8_t>;
using NS = int64_t;
static NS stamp() {
    using namespace std::chrono;
    return duration_cast<nanoseconds>(steady_clock::now().time_since_epoch()).count();
}
static uint64_t rss() {
#ifdef _WIN32
    PROCESS_MEMORY_COUNTERS m{};
    if(GetProcessMemoryInfo(GetCurrentProcess(),&m,sizeof m))return m.PeakWorkingSetSize;
#else
    rusage m{};
    if(!getrusage(RUSAGE_SELF,&m))return uint64_t(m.ru_maxrss)*1024;
#endif
    throw std::runtime_error("RSS unavailable");
}
static void require(bool ok,const char* reason){if(!ok)throw std::runtime_error(reason);}

#ifdef TRACE
namespace probe {
struct alignas(64) Lane { uint64_t tiles=0, bytes=0; NS work=0, io=0, finish=0; };
static std::vector<Lane> enc,dec;
static NS enc_plan,dec_plan,enc_team,dec_team,prefix,pack;
static NS now(){return stamp();}
static void reset(int nt){
    enc_plan=dec_plan=enc_team=dec_team=prefix=pack=0;
    enc.assign(nt,{}); dec.assign(nt,{});
}
static void add(std::vector<Lane>& pool,size_t bytes,NS start,NS mid,bool decode){
    auto& t=pool[omp_get_thread_num()];
    NS end=now();
    t.tiles++;t.bytes+=bytes;t.work+=end-start;t.finish=end;
    t.io+=decode?end-mid:mid-start;
}
static void dump(const std::vector<Lane>& pool,NS base){
    std::cout<<'[';
    for(size_t i=0;i<pool.size();++i){
        auto& w=pool[i];
        if(i)std::cout<<',';
        std::cout<<'['<<w.tiles<<','<<w.bytes<<','<<w.work<<','<<w.io<<','<<(w.tiles?w.finish-base:0)<<']';
    }
    std::cout<<']';
}
}
#endif
#if defined(CONTROLS)
#include "zstd.h"
#include "src/bs.inc"
#include "src/fp.inc"
#else
#include SF_HEADER
namespace sf=sievefp_v31;
#endif

struct Job {
    std::string method;
    int nt, rounds;
    std::vector<uint32_t> dims;
    Bytes raw,comp,decoded,pre;
    uint64_t digest=0;
    size_t prev=0;

    void emit(int round,NS a,NS b,NS c,size_t len){
        require(len && len<=comp.size(),"invalid frame length");
        require(decoded.size()>=raw.size() && !std::memcmp(raw.data(),decoded.data(),raw.size()),"byte mismatch");
        uint64_t hash=XXH64(comp.data(),len,0);
        if(round) require(len==prev && hash==digest,"nondeterministic frame");
        prev=len; digest=hash;
        std::cout<<"{\"round\":"<<round<<",\"raw\":"<<raw.size()<<",\"compressed\":"<<len
                 <<",\"xxh64\":\""<<std::hex<<hash<<std::dec<<"\",\"enc_ns\":"<<b-a<<",\"dec_ns\":"<<c-b
                 <<",\"rss\":"<<rss()<<",\"exact\":true";
#ifdef TRACE
        std::cout<<",\"enc_lane\":";probe::dump(probe::enc,a);
        std::cout<<",\"dec_lane\":";probe::dump(probe::dec,b);
        std::cout<<",\"enc_plan_ns\":"<<probe::enc_plan<<",\"dec_plan_ns\":"<<probe::dec_plan
                 <<",\"enc_team_ns\":"<<probe::enc_team<<",\"dec_team_ns\":"<<probe::dec_team
                 <<",\"prefix_ns\":"<<probe::prefix<<",\"pack_ns\":"<<probe::pack;
#endif
    }
#ifdef CONTROLS
    template<lc_asplos25::LcAlgo mode> void fp(int r){
        long long len=0,n=0;
        auto a=stamp();
        lc_asplos25::lc_encode<mode>(raw.data(),raw.size(),nt,comp,len,pre);
        auto b=stamp();
        lc_asplos25::lc_decode<mode>(comp.data(),nt,decoded,n);
        auto c=stamp();
        require(n>0 && size_t(n)==raw.size(),"FP length");
        emit(r,a,b,c,len);
    }
    void control(bool f32,int r){
        using A=lc_asplos25::LcAlgo;
        if(method=="fp_speed")return f32?fp<A::SP_SPEED>(r):fp<A::DP_SPEED>(r);
        if(method=="fp_ratio")return f32?fp<A::SP_RATIO>(r):fp<A::DP_RATIO>(r);
        require(method=="bs64"||method=="bs4m"||method=="z4m","unknown control");
        DsSpec spec;spec.dims=dims;
        bool split=method!="z4m";
        size_t block=method=="bs64"?65536:4194304;
        auto a=stamp();
        size_t len=bs_zstd_mt_compress(raw.data(),raw.size(),spec,f32,split,block,3,nt,comp);
        auto b=stamp();
        bs_zstd_mt_decompress(comp.data(),len,decoded.data(),raw.size(),f32,split,block,nt);
        auto c=stamp();
        emit(r,a,b,c,len);
    }
#else
    template<class T> void sieve(int r){
        sf::SieveConfig cfg;
        sf::SieveStats enc{},dec{};
        size_t len=0,n=0,count=raw.size()/sizeof(T);
#ifdef TRACE
        probe::reset(nt);
        cfg.collect_timing=true;
#endif
        auto a=stamp();
        auto es=sf::compress_parallel_checked<T>(reinterpret_cast<const T*>(raw.data()),count,dims,comp,len,nt,cfg,
                                              cfg.collect_timing?&enc:nullptr);
        auto b=stamp();
        require(es==sf::DecodeStatus::Ok,"SF04 encode error");
        auto ds=sf::decompress_parallel_checked<T>(comp.data(),len,reinterpret_cast<T*>(decoded.data()),count,n,nt,cfg,
                                                cfg.collect_timing?&dec:nullptr);
        auto c=stamp();
        require(ds==sf::DecodeStatus::Ok && n==count,"SF04 decode error");
        emit(r,a,b,c,len);
#ifdef TRACE
        std::cout<<",\"col_demux\":"<<int(enc.col_demux_used);
#define BUCKET(s,k) std::cout<<",\"" #k "_ns\":"<<NS(s.t_##k*1e9+0.5)
        BUCKET(enc,enc_sieve); BUCKET(enc,enc_pred); BUCKET(enc,enc_split); BUCKET(enc,enc_rans);
        BUCKET(dec,dec_rans); BUCKET(dec,dec_unpack); BUCKET(dec,dec_pred); BUCKET(dec,dec_sieve);
#undef BUCKET
#endif
    }
#endif
    void run(bool f32){
        int actual=0;
        omp_set_dynamic(0);
#pragma omp parallel num_threads(nt)
        {
#pragma omp single
            actual=omp_get_num_threads();
        }
        require(actual==nt,"host cannot supply requested worker count");
        decoded.resize(raw.size());
        for(int r=0;r<=rounds;++r){
#ifdef CONTROLS
            control(f32,r);
            std::cout<<",\"zstd_version\":"<<ZSTD_versionNumber();
#else
            if(f32)sieve<float>(r);else sieve<double>(r);
#endif
            std::cout<<",\"team_probe\":"<<actual<<"}\n"<<std::flush;
        }
    }
};
int main(int argc,char**argv) try {
    require(argc>=8,"usage: method nt rounds path dtype copies dims...");
    Job j; j.method=argv[1];j.nt=std::stoi(argv[2]);j.rounds=std::stoi(argv[3]);
    bool f32=std::string(argv[5])=="f32";
    size_t copies=std::stoull(argv[6]);
    std::ifstream src(argv[4],std::ios::binary|std::ios::ate);
    require(src.good() && src.tellg()>0,"input");
    size_t unit=size_t(src.tellg()); src.seekg(0);
    size_t total=f32?4:8;
    for(int i=7;i<argc;i++){j.dims.push_back(std::stoul(argv[i])); total*=j.dims.back();}
    require(copies>=1 && copies<=32 && total==unit*copies && j.nt>0 && j.rounds>0,"job dimensions");
    j.raw.resize(total);
    require(bool(src.read(reinterpret_cast<char*>(j.raw.data()),unit)),"short read");
    for(size_t i=1;i<copies;i++)std::memcpy(j.raw.data()+i*unit,j.raw.data(),unit);
    j.run(f32);
    return 0;
} catch(const std::exception& e){ std::cerr<<e.what()<<'\n';return 1; }
