// Persistent timing worker for the matched-layout comparison.
// Usage: <binary> <threads> <path> <dtype:f32|f64> <dims...>
// Reads commands on stdin: warmup | run | quit. Emits one JSON object per line.
// Timing covers the codec call only: caller-side setup and the post-timing
// byte comparison / fingerprint are excluded, matching the prior server protocol.
#include <algorithm>
#include <cassert>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <type_traits>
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

static uint64_t peak_rss() {
#ifdef _WIN32
    PROCESS_MEMORY_COUNTERS m{};
    if (GetProcessMemoryInfo(GetCurrentProcess(), &m, sizeof m)) return m.PeakWorkingSetSize;
    return 0;
#else
    rusage m{};
    if (!getrusage(RUSAGE_SELF, &m)) return uint64_t(m.ru_maxrss) * 1024;
    return 0;
#endif
}

static void require(bool ok, const char* reason) {
    if (!ok) throw std::runtime_error(reason);
}

#if defined(CONTROLS)
#include "zstd.h"
#include "src/bs.inc"
#else
#include SF_HEADER
namespace sf = sievefp_v31;
#endif

struct Job {
    int nt;
    std::vector<uint32_t> dims;
    Bytes raw, comp, decoded;
    size_t prev_len = 0;
    uint64_t prev_hash = 0;
    bool has_prev = false;

    void emit(bool warmup, NS a, NS b, NS c, size_t len, uint64_t hash) {
        require(len > 0 && len <= comp.size(), "invalid frame length");
        require(decoded.size() >= raw.size() &&
                !std::memcmp(raw.data(), decoded.data(), raw.size()), "byte mismatch");
        if (has_prev) require(len == prev_len && hash == prev_hash, "nondeterministic frame");
        prev_len = len;
        prev_hash = hash;
        has_prev = true;
        std::cout << "{\"method\":\"" << METHOD_NAME << "\",\"warmup\":" << (warmup ? "true" : "false")
                  << ",\"raw\":" << raw.size() << ",\"compressed\":" << len
                  << ",\"xxh64\":\"" << std::hex << hash << std::dec << "\",\"enc_ns\":" << (b - a)
                  << ",\"dec_ns\":" << (c - b) << ",\"rss\":" << peak_rss() << ",\"exact\":true}\n"
                  << std::flush;
    }

#if defined(CONTROLS)
    void run_bs64(bool warmup) {
        DsSpec spec;
        spec.dims = dims;
        auto a = stamp();
        size_t len = bs_zstd_mt_compress(raw.data(), raw.size(), spec, f32_job,
                                         true, 65536, 3, nt, comp);
        auto b = stamp();
        bs_zstd_mt_decompress(comp.data(), len, decoded.data(), raw.size(),
                              f32_job, true, 65536, nt);
        auto c = stamp();
        uint64_t hash = XXH64(comp.data(), len, 0);
        emit(warmup, a, b, c, len, hash);
    }
    void run_encoded(bool warmup) { run_bs64(warmup); }
#else
    template <class T>
    void run_sf04_t(bool warmup) {
        sf::SieveConfig cfg;
        sf::SieveStats stats{};
        size_t len = 0, n = 0, count = raw.size() / sizeof(T);
        auto a = stamp();
        auto es = sf::compress_parallel_checked<T>(
            reinterpret_cast<const T*>(raw.data()), count, dims, comp, len, nt, cfg, &stats);
        auto b = stamp();
        require(es == sf::DecodeStatus::Ok, "SF04 encode error");
        auto ds = sf::decompress_parallel_checked<T>(
            comp.data(), len, reinterpret_cast<T*>(decoded.data()), count, n, nt, cfg, nullptr);
        auto c = stamp();
        require(ds == sf::DecodeStatus::Ok && n == count, "SF04 decode error");
        uint64_t hash = XXH64(comp.data(), len, 0);
        emit(warmup, a, b, c, len, hash);
    }
    void run_encoded(bool warmup) {
        require(!dims.empty() && dims.size() <= 3, "shape");
        // f32 vs f64 is chosen by the dtype used at construction.
        if (f32_job) {
            require(raw.size() % 4 == 0, "f32 size");
            run_sf04_t<float>(warmup);
        } else {
            require(raw.size() % 8 == 0, "f64 size");
            run_sf04_t<double>(warmup);
        }
    }
#endif
    bool f32_job = true;
};

int main(int argc, char** argv) try {
    require(argc >= 5, "usage: worker nt path dtype dims...");
    Job j;
    j.nt = std::stoi(argv[1]);
    j.f32_job = std::string(argv[3]) == "f32";
    size_t total = j.f32_job ? 4 : 8;
    for (int i = 4; i < argc; ++i) {
        j.dims.push_back(std::stoul(argv[i]));
        total *= j.dims.back();
    }
    require(j.nt > 0 && total > 0, "job arguments");
    std::ifstream src(argv[2], std::ios::binary | std::ios::ate);
    require(src.good() && src.tellg() > 0, "input");
    size_t unit = size_t(src.tellg());
    require(unit == total, "input size does not match shape");
    src.seekg(0);
    j.raw.resize(total);
    require(bool(src.read(reinterpret_cast<char*>(j.raw.data()), unit)), "short read");

    omp_set_dynamic(0);
    int actual = 0;
#pragma omp parallel num_threads(j.nt)
    {
#pragma omp single
        actual = omp_get_num_threads();
    }
    require(actual == j.nt, "host cannot supply requested worker count");
    j.decoded.resize(j.raw.size());

    std::cout << "{\"ready\":true,\"method\":\"" << METHOD_NAME << "\",\"threads\":" << j.nt
              << ",\"raw\":" << j.raw.size() << "}\n" << std::flush;

    std::string line;
    while (std::getline(std::cin, line)) {
        while (!line.empty() && (line.back() == '\r' || line.back() == ' ' || line.back() == '\t')) line.pop_back();
        if (line.empty()) continue;
        if (line == "quit") break;
        if (line == "warmup") {
            j.run_encoded(true);
        } else if (line == "run") {
            j.run_encoded(false);
        } else {
            throw std::runtime_error("unknown command: " + line);
        }
    }
    return 0;
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}
