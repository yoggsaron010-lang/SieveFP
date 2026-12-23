// Reuse the exact CPU component port, not its historical driver or output paths.
#define main archived_fpcompress_driver
#include "../../src/bench_tpds_fpcompress.cpp"
#undef main
#include <iomanip>
#include <stdexcept>
using Clock = std::chrono::steady_clock;
using Bytes = std::vector<uint8_t>;
using Algo = lc_asplos25::LcAlgo;

static void emit(Clock::time_point a, Clock::time_point b, Clock::time_point c, size_t len) {
    std::cout << len << ' ' << std::chrono::duration<double>(b-a).count()
              << ' ' << std::chrono::duration<double>(c-b).count() << '\n';
}

template<Algo mode>
static void fp(const Bytes& raw, int nt) {
    std::vector<lc_asplos25::byte> stream, decoded, pre;
    long long len=0, count=0;
    for (int i=0; i<4; ++i) {
        auto start=Clock::now();
        lc_asplos25::lc_encode<mode>(raw.data(),raw.size(),nt,stream,len,pre);
        auto mid=Clock::now();
        lc_asplos25::lc_decode<mode>(stream.data(),nt,decoded,count);
        auto end=Clock::now();
        if (len<=0 || size_t(count)!=raw.size() || std::memcmp(raw.data(),decoded.data(),raw.size()))
            throw std::runtime_error("FPcompress round trip");
        emit(start,mid,end,len);
    }
}

template<class T>
static void run(const Bytes& raw, int nt, int method, const std::vector<uint32_t>& dims) {
    if(method==1) return fp<sizeof(T)==4 ? Algo::SP_SPEED : Algo::DP_SPEED>(raw,nt);
    if(method==2) return fp<sizeof(T)==4 ? Algo::SP_RATIO : Algo::DP_RATIO>(raw,nt);
    const auto n=raw.size()/sizeof(T);
    Bytes stream;
    std::vector<T> result(n);
    sf::SieveConfig cfg;
    cfg.collect_timing=false;
    const auto* in=reinterpret_cast<const T*>(raw.data());
    size_t len=0, count=0;
    for(int i=0;i<4;++i){
        auto start=Clock::now();
        auto enc=sf::compress_parallel_checked<T>(in,n,dims,stream,len,nt,cfg);
        auto mid=Clock::now();
        if(enc!=sf::DecodeStatus::Ok) throw std::runtime_error("SF04 encode");
        auto dec=sf::decompress_parallel_checked<T>(stream.data(),len,result.data(),n,count,nt,cfg);
        auto end=Clock::now();
        if(dec!=sf::DecodeStatus::Ok || count!=n || std::memcmp(in,result.data(),raw.size()))
            throw std::runtime_error("SF04 round trip");
        emit(start,mid,end,len);
    }
}

int main(int argc,char** argv){
    if(argc<6)return 1;
    int nt=std::stoi(argv[3]), method=std::stoi(argv[4]);
    std::vector<uint32_t> dims;
    size_t bytes=std::string(argv[2])=="f32" ? 4 : 8;
    for(int k=5;k<argc;++k){dims.push_back(std::stoul(argv[k]));bytes*=dims.back();}
    std::ifstream input(argv[1],std::ios::binary);
    Bytes raw(bytes);
    if(!input.read((char*)raw.data(),bytes) || input.peek()!=EOF) return 2;
    std::cout<<std::setprecision(12);
    if(std::string(argv[2])=="f32")run<float>(raw,nt,method,dims);
    else run<double>(raw,nt,method,dims);
}
