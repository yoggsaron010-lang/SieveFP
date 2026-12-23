#include "access_codec.hpp"
#include <zstd.h>
#include <fstream>
#include <iostream>
#include <random>
#include <stdexcept>

namespace sf = sievefp_v31;
namespace d = sf::detail;
using namespace std;
void check(bool ok) { if (!ok) throw runtime_error("access invariant failed"); }

template<class T> struct Split {
    static constexpr size_t block = 65536 / sizeof(T);
    size_t n;
    vector<size_t> offsets{0};
    vector<unsigned char> stream;
    vector<unsigned char> scratch = vector<unsigned char>(65536);
    unique_ptr<ZSTD_DCtx, decltype(&ZSTD_freeDCtx)> dc{ZSTD_createDCtx(), ZSTD_freeDCtx};
    explicit Split(const vector<T>& source): n(source.size()) {
        unique_ptr<ZSTD_CCtx, decltype(&ZSTD_freeCCtx)> cc(ZSTD_createCCtx(), ZSTD_freeCCtx);
        check(dc && cc);
        vector<unsigned char> tmp(ZSTD_compressBound(65536));
        for (size_t base=0; base<n; base+=block) {
            size_t m=min(block,n-base), bytes=m*sizeof(T);
            auto raw=reinterpret_cast<const unsigned char*>(source.data()+base);
            for(size_t i=0;i<m;i++) for(size_t p=0;p<sizeof(T);p++)
                scratch[p*m+i]=raw[i*sizeof(T)+p];
            size_t c=ZSTD_compressCCtx(cc.get(),tmp.data(),tmp.size(),scratch.data(),bytes,1);
            check(!ZSTD_isError(c));
            const auto* data=c<bytes ? tmp.data() : raw;
            stream.insert(stream.end(),data,data+min(c,bytes));
            offsets.push_back(stream.size()); // length == bytes denotes raw fallback
        }
    }
    size_t read(size_t start,size_t len,T* dst) {
        check(start<=n && len<=n-start && len);
        size_t end=start+len, first=start/block, last=(end-1)/block;
        for(size_t b=first;b<=last;b++) {
            size_t base=b*block,m=min(block,n-base),bytes=m*sizeof(T);
            size_t lo=max(start,base), hi=min(end,base+m);
            auto out=reinterpret_cast<unsigned char*>(dst+ (lo-start));
            size_t c=offsets[b+1]-offsets[b];
            auto in=stream.data()+offsets[b];
            if(c==bytes) memcpy(out,in+(lo-base)*sizeof(T),(hi-lo)*sizeof(T));
            else {
                check(ZSTD_decompressDCtx(dc.get(),scratch.data(),bytes,in,c)==bytes);
                for(size_t i=0;i<hi-lo;i++) for(size_t p=0;p<sizeof(T);p++)
                    out[i*sizeof(T)+p]=scratch[p*m+(lo-base)+i];
            }
        }
        return last-first+1;
    }
};

struct Shape { const char* name; size_t depth,height,width,reps; };
template<class T> void study(const char* name,const char* file,vector<uint32_t> dims,Shape box) {
    size_t nx=dims.back(),ny=dims[dims.size()-2],nz=dims.size()==3?dims[0]:1;
    size_t plane=nx*ny,n=nz*plane;
    vector<T> raw(n);
    ifstream f(file,ios::binary);
    check(bool(f.read(reinterpret_cast<char*>(raw.data()),n*sizeof(T))) && f.peek()==EOF);
    vector<uint8_t> comp;
    size_t bytes=0;
    check(sf::compress_checked<T>(raw.data(),n,dims,comp,bytes)==sf::DecodeStatus::Ok);
    d::Sf04Index idx;
    check(d::parse_sf04_index<T>(comp.data(),bytes,idx)==sf::DecodeStatus::Ok);
    check(!idx.stream_col_demux && idx.ndims==dims.size() && idx.n_elems==n);
    sf::DecodeContext<T> context;
    auto ws=context.ensure(); check(ws!=nullptr);
    sf::SieveConfig cfg;
    Split<T> split(raw);
    using Clock=chrono::steady_clock;
    const int orders[6][3]={{0,1,2},{1,2,0},{2,0,1},{0,2,1},{2,1,0},{1,0,2}};
    for(unsigned seed: {20261215u,20261216u,20261217u}) {
        for(auto q: {Shape{"point",1,1,1,7002}, Shape{"range",1,1,10000,7002}, box}) {
            cerr<<name<<' '<<seed<<' '<<q.name<<endl;
            mt19937_64 rng(seed), warm(seed+100);
            size_t count=q.depth*q.height*q.width;
            vector<T> expected(count),out(count);
            vector<size_t> rows;
            rows.reserve(q.depth*q.height);
            for(size_t k=0;k<q.reps+12;k++) {
                auto &gen=k<12?warm:rng;
                auto draw=[&](size_t last){return uniform_int_distribution<size_t>(0,last)(gen);};
                rows.clear();
                if(q.height==1) rows.push_back(draw(n-count));
                else {
                    size_t z=draw(nz-q.depth), y=draw(ny-q.height), x=draw(nx-q.width);
                    for(size_t dz=0;dz<q.depth;dz++) for(size_t dy=0;dy<q.height;dy++)
                        rows.push_back((z+dz)*plane+(y+dy)*nx+x);
                }
                for(size_t r=0;r<rows.size();r++)
                    memcpy(expected.data()+r*q.width,raw.data()+rows[r],q.width*sizeof(T));
                long long ns[3]={}; size_t blocks[3]={};
                for(int method: orders[(k+seed)%6]) {
                    // Ensure a partial write cannot inherit the previous method's correct bytes.
                    for(size_t i=0;i<count*sizeof(T);i++)
                        reinterpret_cast<unsigned char*>(out.data())[i]=~reinterpret_cast<unsigned char*>(expected.data())[i];
                    auto t0=Clock::now();
                    for(size_t r=0;r<rows.size();r++) {
                        auto dst=out.data()+r*q.width;
                        if(method==2) blocks[method]+=split.read(rows[r],q.width,dst);
                        else {
                            sf::RangeStats stats{};
                            check(d::read_range_from_index<T>(comp.data(),idx,rows[r],q.width,dst,q.width,
                                  *ws,cfg,&stats,method==1)==sf::DecodeStatus::Ok);
                            blocks[method]+=stats.n_tiles_decoded;
                        }
                    }
                    ns[method]=chrono::duration_cast<chrono::nanoseconds>(Clock::now()-t0).count();
                    check(memcmp(out.data(),expected.data(),count*sizeof(T))==0);
                }
                check(blocks[0] && blocks[0]<=blocks[1] && blocks[2]);
                if(k<12) continue;
                size_t stride=nz==1?nx:plane;
                bool wrap=q.height==1 && rows[0]/stride!=(rows[0]+q.width-1)/stride;
                cout<<name<<','<<seed<<','<<q.name<<','<<q.depth<<','<<q.height<<','<<q.width<<','<<rows[0]<<','<<wrap;
                for(int m=0;m<3;m++) cout<<','<<ns[m]<<','<<blocks[m];
                cout<<'\n';
            }
        }
    }
}
int main() {
    cout<<"dataset,seed,shape,d,h,w,start,wrap,minimal,mt,bbox,bt,bs,zt\n";
    cerr<<"Zstd "<<ZSTD_versionString()<<endl;
    study<float>("copper_d2x","data/blind_v3/blind3_sci_copper_d2x_f32.bin",{83,1077290},{"rectangle",1,8,256,360});
    study<double>("astro_mhd","data/external_blind/astro_mhd_f64",{130,514,1026},{"subvolume",4,4,32,360});
    cout.flush(); check(bool(cout));
}
