#include "original.inc"
#ifndef _WIN32
#error Windows direct IO required
#endif

static void fresh(const std::string& path, const uint8_t* data, size_t n) {
    HANDLE h = CreateFileA(path.c_str(), GENERIC_WRITE, 0, nullptr, CREATE_NEW,
                           FILE_ATTRIBUTE_NORMAL, nullptr);
    if (h == INVALID_HANDLE_VALUE) throw std::runtime_error(path);
    DWORD done = 0;
    bool ok = n <= MAXDWORD && WriteFile(h, data, DWORD(n), &done, nullptr)
              && done == n && FlushFileBuffers(h);
    if (!CloseHandle(h) || !ok || fs::file_size(path) != n) throw std::runtime_error(path);
}

int main(int argc, char** argv) try {
    if (argc != 9) return 2;
    const auto& d = dsets.at(std::stoi(argv[1]));
    const std::string dir = std::string(argv[2]) + '/';
    const std::string paths[] = {dir+"raw", dir+"sf04", dir+"bsz3"};
    const size_t esz = d.dtype == "f32" ? 4 : 8;
    std::ifstream input(d.rel_path, std::ios::binary);
    std::vector<uint8_t> raw(fs::file_size(d.rel_path));
    if (!input.read(reinterpret_cast<char*>(raw.data()), raw.size()) || raw.size()%esz) return 3;
    input.close();
    const size_t ne = raw.size()/esz;
    sf::SieveConfig cfg; cfg.collect_timing = false;
    size_t sizes[] = {raw.size(),0,0};
    {
        std::vector<uint8_t> s,z;
        auto status = esz == 4 ? sf::compress_parallel_checked<float>(
            reinterpret_cast<const float*>(raw.data()), ne, d.dims, s, sizes[1], NT, cfg)
            : sf::compress_parallel_checked<double>(
            reinterpret_cast<const double*>(raw.data()), ne, d.dims, s, sizes[1], NT, cfg);
        if (status != sf::DecodeStatus::Ok || !sizes[1] || sizes[1]>s.size()) return 4;
        bsz3_64k_compress(raw.data(),raw.size(),esz,NT,z);
        sizes[2] = z.size();
        fresh(paths[0],raw.data(),sizes[0]);
        fresh(paths[1],s.data(),sizes[1]);
        fresh(paths[2],z.data(),sizes[2]);
    }
    AlignedBuf io; io.reserve(std::max({sizes[0],sizes[1],sizes[2]}));
    std::vector<uint8_t> out(raw.size());
    using Clock = std::chrono::steady_clock;
    auto ns = [](auto t){return std::chrono::duration_cast<std::chrono::nanoseconds>(t).count();};
    for (int round=0; round<=6; ++round) {
        std::string order = round ? argv[2+round] : "012";
        for (int pos=0; pos<3; ++pos) {
            int k = order.at(pos)-'0';
            size_t count = 0;
            auto status = sf::DecodeStatus::Ok;
            if (k) std::memset(out.data(),0xa5,out.size());
            auto a = Clock::now();
            read_direct_nvme(paths[k],io.ptr,sizes[k]);
            auto b = Clock::now();
            if (k == 1) {
                status = esz == 4 ? sf::decompress_parallel_checked<float>(io.ptr,sizes[k],
                    reinterpret_cast<float*>(out.data()),ne,count,NT,cfg)
                    : sf::decompress_parallel_checked<double>(io.ptr,sizes[k],
                    reinterpret_cast<double*>(out.data()),ne,count,NT,cfg);
            } else if (k == 2) {
                bsz3_64k_decompress(io.ptr,sizes[k],out.data(),raw.size(),esz,NT);
            }
            auto c = k ? Clock::now() : b;
            if (status != sf::DecodeStatus::Ok || (k==1 && count!=ne) ||
                std::memcmp(raw.data(),k ? out.data() : io.ptr,raw.size())) return 5;
            std::cout << d.name << ',' << round << ',' << pos+1 << ',' << k << ',' << sizes[k]
                      << ',' << ns(b-a) << ',' << ns(c-b) << ',' << ns(c-a) << ",1\n";
        }
    }
    return 0;
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n'; return 6;
}
