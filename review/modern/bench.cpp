// Use the existing component port, never its hard-coded driver or log paths.
#define main unused_original_main
#include "../../src/bench_tpds_fpcompress.cpp"
#undef main

using Clock = std::chrono::steady_clock;
template<class T>
void serial(const std::vector<uint8_t>& raw, std::vector<uint32_t> dims, int reps) {
    sf::EncodeContext<T> ec;
    sf::DecodeContext<T> dc;
    sf::SieveConfig cfg;
    cfg.collect_timing = false;
    const auto* x = reinterpret_cast<const T*>(raw.data());
    const auto n = raw.size()/sizeof(T);
    std::vector<T> y(n);
    std::vector<uint8_t> buf;
    buf.reserve(raw.size()+1024*1024);
    std::ostringstream enc, dec;
    size_t bytes = 0, written = 0;
    for (int i=0; i<=reps; ++i) {
        size_t m = i==0 && reps==1 ? std::min(n,size_t(262144)) : n;
        auto shape = m==n ? dims : std::vector<uint32_t>{uint32_t(m)};
        auto start = Clock::now();
        auto e = sf::compress_checked(x,m,shape,buf,bytes,cfg,nullptr,&ec);
        auto mid = Clock::now();
        if(e!=sf::DecodeStatus::Ok) throw std::runtime_error("encode");
        auto d = sf::decompress_checked(buf.data(),bytes,y.data(),m,written,cfg,nullptr,&dc);
        auto end = Clock::now();
        if(d!=sf::DecodeStatus::Ok || written!=m || std::memcmp(x,y.data(),m*sizeof(T)))
            throw std::runtime_error("decode mismatch");
        if(i>0) {
            enc << (i>1 ? ",":"") << std::setprecision(12) << std::chrono::duration<double>(mid-start).count();
            dec << (i>1 ? ",":"") << std::setprecision(12) << std::chrono::duration<double>(end-mid).count();
        }
    }
    std::cout << "{\"bit_exact\":true,\"comp_bytes\":" << bytes << ",\"enc_1t\":[" << enc.str()
              << "],\"dec_1t\":[" << dec.str() << "]}\n";
}

template<class T>
void run(const std::vector<uint8_t>& raw, std::vector<uint32_t> dims, bool fresh) {
    using A = lc_asplos25::LcAlgo;
    serial<T>(raw,{uint32_t(raw.size()/sizeof(T))},fresh?3:1);
    if (!fresh) {
        if (dims.size()>1) serial<T>(raw,dims,1);
        return;
    }
    write_cell(std::cout,run_sieve_bench<T>(raw,dims)); std::cout << '\n';
    write_cell(std::cout,run_lc_bench<sizeof(T)==4?A::SP_SPEED:A::DP_SPEED>(raw)); std::cout << '\n';
    write_cell(std::cout,run_lc_bench<sizeof(T)==4?A::SP_RATIO:A::DP_RATIO>(raw)); std::cout << '\n';
}
int main(int argc, char** argv) {
    if (argc<5) return 2;
    auto raw=read_bin(argv[1]);
    std::vector<uint32_t> dims;
    for(int i=4;i<argc;i++) dims.push_back(std::stoul(argv[i]));
    bool fresh=std::string(argv[3])=="3";
    if(std::string(argv[2])=="f32") run<float>(raw,dims,fresh);
    else run<double>(raw,dims,fresh);
}
