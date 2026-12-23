#include <fstream>
#include <iostream>
#include <iomanip>
#include <string>
#include <chrono>
#include <omp.h>
#include <zstd.h>
#include "sieve_rans.hpp"

namespace sf = sievefp_v31;
using namespace std;
using Bytes = vector<uint8_t>;
using Clock = chrono::steady_clock;
constexpr int NT = 8;
void check(bool ok) { if (!ok) { cerr << "benchmark invariant failed\n"; abort(); } }
struct Zctx {
    ZSTD_CCtx* c = ZSTD_createCCtx();
    ZSTD_DCtx* d = ZSTD_createDCtx();
    Zctx(){ check(c && d); }
    ~Zctx(){ ZSTD_freeCCtx(c); ZSTD_freeDCtx(d); }
};
thread_local Zctx z;
// Compressed: high byte of size plus one, low byte, frame. Zero denotes raw.
// Keep the same n+1 return bound as native by using a one-byte raw marker.
size_t zenc(const uint8_t* s, size_t n, uint8_t* d) {
    check(n <= 8192);
    size_t k = ZSTD_compressCCtx(z.c, d+2, ZSTD_compressBound(n), s, n, 3);
    check(!ZSTD_isError(k));
    if (k+2 >= n+1) { d[0]=0; memcpy(d+1,s,n); return n+1; }
    d[0]=uint8_t(k>>8)+1; d[1]=uint8_t(k); return k+2;
}
bool zdec(const uint8_t* s,size_t avail,size_t n,uint8_t* d,size_t& used) {
    if (!avail) return false;
    if (!s[0]) { if(avail<n+1) return false; memcpy(d,s+1,n); used=n+1; return true; }
    if (avail<2) return false;
    size_t k=(size_t(s[0]-1)<<8)+s[1]; used=k+2;
    return used<=avail && ZSTD_decompressDCtx(z.d,d,n,s+2,k)==n;
}
struct Stream { Bytes input; int alpha,site; bool huf; size_t out=0,off=0,plain=0; };
struct Tile {
    vector<Stream> calls;
    Bytes dictionary;
    int pred=-1,inner=-1,mode=-1,flags=-1;
    size_t bp=0,d10=0,narrow=0;
};
static vector<Tile> tape;
static bool capture=false, use_zstd=false;
static thread_local Tile* tile_log=nullptr;
size_t dispatch(int site,const uint8_t* s,size_t n,uint8_t* d,sf::RansScratch& w,int alpha,bool huf) {
    if(capture && n) tile_log->calls.push_back({Bytes(s,s+n),alpha,site,huf});
    return use_zstd ? zenc(s,n,d) : sf::rans_compress_u8(s,n,d,w,alpha,huf);
}
bool restore(const uint8_t* s,size_t cap,size_t n,uint8_t* d,sf::RansScratch& w,size_t& used) {
    return use_zstd ? zdec(s,cap,n,d,used) : sf::rans_decompress_u8_safe(s,cap,n,d,w,used);
}
#include "instrumented.hpp"

double seconds(Clock::time_point a,Clock::time_point b){return chrono::duration<double>(b-a).count();}
void replay(int index) {
    size_t bytes=0,space=0,calls=0,dict=0,counts[6]={};
    for(auto& t:tape){
        check(t.mode>=0); dict+=t.dictionary.size();
        for(auto& s:t.calls){
            s.off=space; s.plain=bytes;
            space+=s.input.size()+1024; bytes+=s.input.size(); ++calls; ++counts[s.site];
        }
    }
    cout<<"capture "<<tape.size()<<' '<<calls<<' '<<bytes<<' '<<dict;
    for(auto c:counts) cout<<' '<<c;
    cout<<endl;
    if(!calls) return;
    Bytes encoded(space), decoded(bytes);
    vector<sf::RansScratch> work(NT);
    for(int r=-1;r<4;++r) for(int slot=0;slot<2;++slot){
        bool backend=(index+r+slot+2)%2;
        auto start=Clock::now();
        #pragma omp parallel for schedule(static) num_threads(NT)
        for(ptrdiff_t i=0;i<ptrdiff_t(tape.size());++i){
            auto& w=work[omp_get_thread_num()];
            for(auto& s:tape[i].calls){
                auto d=encoded.data()+s.off;
                s.out=backend ? zenc(s.input.data(),s.input.size(),d) : sf::rans_compress_u8(s.input.data(),s.input.size(),d,w,s.alpha,s.huf);
            }
        }
        auto mid=Clock::now();
        #pragma omp parallel for schedule(static) num_threads(NT)
        for(ptrdiff_t i=0;i<ptrdiff_t(tape.size());++i){
            auto& w=work[omp_get_thread_num()];
            for(auto& s:tape[i].calls){
                auto src=encoded.data()+s.off,dst=decoded.data()+s.plain;
                size_t n=s.input.size(),used=0;
                check((backend ? zdec(src,s.out,n,dst,used) : sf::rans_decompress_u8_safe(src,s.out,n,dst,w,used)) && used==s.out);
            }
        }
        auto end=Clock::now(); size_t compressed=0;
        for(auto& t:tape) for(auto& s:t.calls){
            check(!memcmp(decoded.data()+s.plain,s.input.data(),s.input.size())); compressed+=s.out;
        }
        if(r>=0) cout<<"replay "<<r<<' '<<slot<<' '<<backend<<' '<<bytes<<' '<<compressed<<' '<<seconds(start,mid)<<' '<<seconds(mid,end)<<endl;
    }
}

template<class P> void run(int index,const string& path,const vector<uint32_t>& dims) {
    size_t n=1; for(auto d:dims)n*=d;
    const size_t bytes=n*sizeof(P);
    vector<P> input(n),decoded(n);
    ifstream f(path,ios::binary|ios::ate); check(f && size_t(f.tellg())==bytes);
    f.seekg(0); check(bool(f.read(reinterpret_cast<char*>(input.data()),bytes)));
    Bytes out(bytes+bytes/32+65536);
    for(int r=-1;r<4;++r) for(int slot=0;slot<4;++slot){
        int arm=r<0 ? slot : (index+r+slot)%4;
        use_zstd=arm%2; capture=(r<0 && arm==0);
        sf::SieveConfig cfg;
        if(arm>=2){ cfg.fast_candidate_gates=false; cfg.min_alt_gain_permille=0; }
        size_t cb=0,got=0; sf::SieveStats st{};
        auto start=Clock::now();
        auto enc=sf::compress_parallel_checked(input.data(),n,dims,out,cb,NT,cfg,&st);
        auto mid=Clock::now();
        auto dec=sf::decompress_parallel_checked(out.data(),cb,decoded.data(),n,got,NT,cfg);
        auto end=Clock::now();
        check(enc==sf::DecodeStatus::Ok && dec==sf::DecodeStatus::Ok && got==n && !memcmp(input.data(),decoded.data(),bytes));
        if(r>=0) cout<<"online "<<r<<' '<<slot<<' '<<arm<<' '<<bytes<<' '<<cb<<' '<<seconds(start,mid)<<' '<<seconds(mid,end)<<' '<<st.n_blocks<<' '<<st.n_bplane_tried<<' '<<st.n_dict10_tried<<' '<<st.n_f32_narrow_tried<<' '<<st.n_bplane<<' '<<st.n_dict10<<' '<<st.n_f32_narrow<<' '<<st.n_raw<<endl;
    }
    replay(index);
}
int main(int argc,char** argv){
    check(argc>=6); omp_set_dynamic(0);
    #pragma omp parallel num_threads(NT)
    { check(omp_get_num_threads()==NT); }
    cout<<setprecision(12)<<"version "<<ZSTD_versionString()<<' '<<NT<<endl;
    vector<uint32_t> dims; for(int i=5;i<argc;++i)dims.push_back(stoul(argv[i]));
    if(string(argv[3])=="f32")run<float>(stoi(argv[1]),argv[4],dims);
    else run<double>(stoi(argv[1]),argv[4],dims);
}
