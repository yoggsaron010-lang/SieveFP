// Size-only control. Export the actual SF04 plan so that Pcodec need not
// reimplement demultiplexing, clipped edges, or brick traversal.
#include "../../src/sievefp_v311/sieve_codec.hpp"
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>

namespace sf = sievefp_v31;

template<class T>
void run(const char* file, const std::vector<uint32_t>& dims) {
    std::ifstream input(file, std::ios::binary | std::ios::ate);
    const std::streamoff bytes = input.tellg();
    if (bytes <= 0 || bytes % sizeof(T)) throw std::runtime_error("invalid array");
    std::vector<T> x(bytes / sizeof(T)), y(x.size());
    if (!input.seekg(0).read(reinterpret_cast<char*>(x.data()), bytes))
        throw std::runtime_error("read failure");

    auto measure = [&](const std::vector<uint32_t>& shape, sf::SieveStats& stats) {
        std::vector<uint8_t> frame;
        size_t len = 0, written = 0;
        if (sf::compress_checked(x.data(), x.size(), shape, frame, len, {}, &stats)
            != sf::DecodeStatus::Ok) throw std::runtime_error("encode failure");
        std::memset(y.data(), 0, bytes);
        if (sf::decompress_checked(frame.data(), len, y.data(), y.size(), written)
            != sf::DecodeStatus::Ok || written != x.size() || std::memcmp(x.data(), y.data(), bytes))
            throw std::runtime_error("SF04 round trip failed");
        return len;
    };
    sf::SieveStats flat_stats, stats;
    const size_t flat = measure({uint32_t(x.size())}, flat_stats);
    const size_t shaped = measure(dims, stats);

    std::vector<sf::detail::TileDesc> plan;
    sf::detail::build_tile_plan(dims.size(), dims.data(), x.size(), stats.col_demux_used, plan);
    const size_t row = dims.back(), plane = dims.size() == 3 ? row * dims[1] : 0;
    std::cout << "{\"sf_flat\":" << flat << ",\"sf_shaped\":" << shaped
              << ",\"demux\":" << std::boolalpha << stats.col_demux_used
              << ",\"bswap\":" << stats.bswap_used << "}\n";
    // Word offsets, then extents. A column is just a width-one rectangle.
    std::cout << row << ' ' << plane << '\n';
    for (const auto& t : plan) {
        const size_t first = dims.size() == 1 ? t.off1d : t.z0 * plane + t.y0 * row + t.x0;
        std::cout << first << ' ' << t.tw << ' ' << t.th << ' ' << t.td << '\n';
    }
}

int main(int argc, char** argv) {
    if (argc < 4 || argc > 6) return 2;
    std::vector<uint32_t> dims;
    for (int i = 3; i < argc; ++i) dims.push_back(std::stoul(argv[i]));
    if (std::string(argv[2]) == "f32") run<float>(argv[1], dims);
    else if (std::string(argv[2]) == "f64") run<double>(argv[1], dims);
    else return 2;
}
