#include "sievefp_v311/sieve_codec.hpp"

#if defined(__clang__)
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wunused-local-typedef"
#pragma GCC diagnostic ignored "-Wunused-variable"
#elif defined(__GNUC__)
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wunused-local-typedefs"
#pragma GCC diagnostic ignored "-Wunused-variable"
#endif
#include "sievefp/sieve_codec.hpp"
#if defined(__clang__) || defined(__GNUC__)
#pragma GCC diagnostic pop
#endif

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <immintrin.h>
#include <iostream>
#include <limits>
#include <random>
#include <string>
#include <vector>
#ifdef _OPENMP
#include <omp.h>
#endif

namespace fs = std::filesystem;

static std::vector<uint8_t> read_file(const std::string& p) {
    std::ifstream f(p, std::ios::binary | std::ios::ate);
    if (!f) { std::cerr << "Cannot open " << p << "\n"; std::exit(1); }
    size_t sz = (size_t)f.tellg();
    f.seekg(0, std::ios::beg);
    std::vector<uint8_t> b(sz);
    f.read(reinterpret_cast<char*>(b.data()), sz);
    return b;
}

static void write_file(const std::string& p, const void* ptr, size_t bytes) {
    std::ofstream f(p, std::ios::binary);
    if (!f) { std::cerr << "Cannot write " << p << "\n"; std::exit(1); }
    f.write(reinterpret_cast<const char*>(ptr), bytes);
}

template <typename PT>
static void assert_bit_exact(const PT* a, const PT* b, size_t n, const char* tag) {
    if (n == 0) return;
    if (std::memcmp(a, b, n * sizeof(PT)) != 0) {
        using UT = std::conditional_t<sizeof(PT) == 4, uint32_t, uint64_t>;
        for (size_t i = 0; i < n; ++i) {
            UT ua, ub;
            std::memcpy(&ua, a + i, sizeof(UT));
            std::memcpy(&ub, b + i, sizeof(UT));
            if (ua != ub) {
                std::cerr << "[FAIL] " << tag << " mismatch at i=" << i
                          << " expected=0x" << std::hex << ua << " got=0x" << ub << std::dec << "\n";
                std::exit(1);
            }
        }
    }
}

static std::vector<float> make_dec_f32(size_t n) {
    std::vector<float> v(n);
    for (size_t i = 0; i < n; ++i) {
        int q = int((i * 131u) % 4000u) - 2000;
        v[i] = float(double(q) / 100.0);
    }
    return v;
}

static std::vector<double> make_dec_f64(size_t n) {
    std::vector<double> v(n);
    for (size_t i = 0; i < n; ++i) {
        int q = int((i * 257u) % 20000u) - 10000;
        v[i] = double(q) / 1000.0;
    }
    return v;
}

static std::vector<double> make_bplane_f64(size_t n, uint64_t seed) {
    std::mt19937_64 rng(seed);
    std::vector<double> v(n);
    for (size_t i = 0; i < n; ++i) {
        uint64_t bits = 0x3FE0000000000000ULL | (rng() & 0x000FFFFFFFFFFFFFULL);
        if (i % 10 == 0) bits ^= (1ULL << 63);
        std::memcpy(&v[i], &bits, 8);
    }
    return v;
}

static std::vector<double> make_f32_narrow_f64(size_t n, uint64_t seed) {
    std::mt19937_64 rng(seed);
    std::vector<double> v(n);
    for (size_t i = 0; i < n; ++i) {
        if (i % 97 == 5) {
            v[i] = 1.2345678901234567 + double(i) * 1e-13;
        } else if (i % 199 == 3) {
            v[i] = -0.0;
        } else if (i % 251 == 7) {
            uint64_t nan_u = 0x7FF8000000000042ULL + (i & 7);
            std::memcpy(&v[i], &nan_u, 8);
        } else if (i % 311 == 9) {
            v[i] = std::numeric_limits<double>::denorm_min() * 3.0;
        } else if (i % 353 == 11) {
            v[i] = -std::numeric_limits<double>::infinity();
        } else {
            float f = float(std::sin(double(i) * 0.03) * 50.0 + double(rng() & 0xFF) * 0.01);
            v[i] = double(f);
        }
    }
    return v;
}

static std::vector<double> make_dict10_f64(size_t n, uint64_t seed) {
    std::mt19937_64 rng(seed);
    std::vector<double> vocab(500);
    for (size_t k = 0; k < 500; ++k) {
        uint64_t u = (0x4050000000000000ULL + k * 0x000123456789ULL) ^ (rng() & 0xFFFFULL);
        std::memcpy(&vocab[k], &u, 8);
    }
    std::vector<double> v(n);
    for (size_t i = 0; i < n; ++i) {
        size_t idx = (i % 5 == 0) ? (rng() % 500) : (rng() % 200);
        v[i] = vocab[idx];
    }
    return v;
}

template <typename PT>
static void test_full_mxcsr_workload(const std::vector<PT>& data, const char* tag) {
    using namespace sievefp_v31;
    std::vector<uint8_t> ref_comp;
    size_t ref_cb = 0;
    if (compress_checked(data.data(), data.size(), {(uint32_t)data.size()}, ref_comp, ref_cb) != DecodeStatus::Ok) {
        std::cerr << "[FAIL] ref compress failed on " << tag << "\n";
        std::exit(1);
    }
    Sf04Reader<PT> reader;
    if (reader.open(ref_comp.data(), ref_cb) != DecodeStatus::Ok) {
        std::cerr << "[FAIL] reader.open failed on " << tag << "\n";
        std::exit(1);
    }
    DecodeContext<PT> dctx;
    EncodeContext<PT> ectx;

    const unsigned int orig_csr = _mm_getcsr();
    const unsigned int modes[] = {
        0x1F80u, // default round-to-nearest + masked exceptions + zero sticky flags
        0x3F80u, // downward
        0x5F80u, // upward
        0x7F80u, // towardzero
        0xBFC0u, // FTZ + DAZ + downward
    };

    for (unsigned int target : modes) {
        auto check_csr = [&](const char* op) {
            unsigned int got = _mm_getcsr();
            if (got != target) {
                std::cerr << "[FAIL] Full MXCSR drift in " << tag << " (" << op
                          << "): expected=0x" << std::hex << target << " got=0x" << got << std::dec << "\n";
                std::exit(1);
            }
        };

        std::vector<uint8_t> c1, c4;
        size_t cb1 = 0, cb4 = 0;
        std::vector<PT> d1(data.size()), d4(data.size());
        size_t on1 = 0, on4 = 0;
        PT qbuf[64];

        // 1T compress
        _mm_setcsr(target);
        if (compress_checked(data.data(), data.size(), {(uint32_t)data.size()}, c1, cb1, SieveConfig{}, nullptr, &ectx) != DecodeStatus::Ok) std::exit(1);
        check_csr("compress_1t");
        if (cb1 != ref_cb || std::memcmp(c1.data(), ref_comp.data(), ref_cb) != 0) {
            std::cerr << "[FAIL] MXCSR altered compressed stream (1T) on " << tag << "\n";
            std::exit(1);
        }

        // 4T compress
        _mm_setcsr(target);
        if (compress_parallel_checked(data.data(), data.size(), {(uint32_t)data.size()}, c4, cb4, 4) != DecodeStatus::Ok) std::exit(1);
        check_csr("compress_4t");
        if (cb4 != ref_cb || std::memcmp(c4.data(), ref_comp.data(), ref_cb) != 0) {
            std::cerr << "[FAIL] MXCSR altered compressed stream (4T) on " << tag << "\n";
            std::exit(1);
        }

        // 1T decompress
        _mm_setcsr(target);
        if (decompress_checked(ref_comp.data(), ref_cb, d1.data(), d1.size(), on1, SieveConfig{}, nullptr, &dctx) != DecodeStatus::Ok) std::exit(1);
        check_csr("decompress_1t");
        assert_bit_exact(data.data(), d1.data(), data.size(), tag);

        // 4T decompress
        _mm_setcsr(target);
        if (decompress_parallel_checked(ref_comp.data(), ref_cb, d4.data(), d4.size(), on4, 4) != DecodeStatus::Ok) std::exit(1);
        check_csr("decompress_4t");
        assert_bit_exact(data.data(), d4.data(), data.size(), tag);

        // One-shot range
        _mm_setcsr(target);
        if (decompress_range_checked(ref_comp.data(), ref_cb, 8150, 64, qbuf, 64) != DecodeStatus::Ok) std::exit(1);
        check_csr("range_oneshot");
        assert_bit_exact(data.data() + 8150, qbuf, 64, tag);

        // O(1) Reader range
        _mm_setcsr(target);
        if (reader.read_range(8150, 64, qbuf, 64, dctx) != DecodeStatus::Ok) std::exit(1);
        check_csr("reader_range");
        assert_bit_exact(data.data() + 8150, qbuf, 64, tag);

#ifdef _OPENMP
        // Direct invocation from inside OpenMP worker threads
        int worker_fail = 0;
#pragma omp parallel num_threads(4) reduction(+:worker_fail)
        {
            DecodeContext<PT> wctx;
            PT wq[32];
            _mm_setcsr(target);
            auto st = reader.read_range(100, 32, wq, 32, wctx);
            if (st != DecodeStatus::Ok || _mm_getcsr() != target || std::memcmp(wq, data.data() + 100, 32 * sizeof(PT)) != 0) {
                worker_fail += 1;
            }
            _mm_setcsr(orig_csr);
        }
        if (worker_fail != 0) {
            std::cerr << "[FAIL] OpenMP worker full-MXCSR drift on " << tag << "\n";
            std::exit(1);
        }
#endif
    }
    _mm_setcsr(orig_csr);
}

static void check_backward_compat_dir(const std::string& dir) {
    if (!fs::exists(dir)) { std::cerr << "Missing golden dir: " << dir << "\n"; std::exit(1); }
    for (const char* stem : {"dec_f32", "dec_f64", "mix_f32", "mix_f64"}) {
        auto bin = read_file(dir + "/" + stem + ".bin");
        auto raw = read_file(dir + "/" + stem + ".raw");
        bool is_f32 = std::string(stem).find("f32") != std::string::npos;
        if (is_f32) {
            size_t n = raw.size() / 4;
            std::vector<float> dec(n);
            size_t out_n = 0;
            auto st = sievefp_v31::decompress_checked<float>(bin.data(), bin.size(), dec.data(), n, out_n);
            if (st != sievefp_v31::DecodeStatus::Ok || out_n != n) {
                std::cerr << "[FAIL] v3.1 golden " << dir << "/" << stem << " st=" << (int)st << "\n";
                std::exit(1);
            }
            assert_bit_exact(reinterpret_cast<const float*>(raw.data()), dec.data(), n, stem);
        } else {
            size_t n = raw.size() / 8;
            std::vector<double> dec(n);
            size_t out_n = 0;
            auto st = sievefp_v31::decompress_checked<double>(bin.data(), bin.size(), dec.data(), n, out_n);
            if (st != sievefp_v31::DecodeStatus::Ok || out_n != n) {
                std::cerr << "[FAIL] v3.1 golden " << dir << "/" << stem << " st=" << (int)st << "\n";
                std::exit(1);
            }
            assert_bit_exact(reinterpret_cast<const double*>(raw.data()), dec.data(), n, stem);
        }
    }
}

int main(int argc, char** argv) {
    using namespace sievefp_v31;
    std::string mode = (argc >= 2) ? argv[1] : "";
    std::string gdir = (argc >= 3) ? argv[2] : "";

    if (mode == "--gen-golden") {
        fs::create_directories(gdir);
        auto a = make_bplane_f64(16384, 1);
        auto b = make_f32_narrow_f64(16384, 2);
        auto c = make_dict10_f64(16384, 3);
        std::vector<uint8_t> comp;
        auto save_pair = [&](const std::string& name, const std::vector<double>& v) {
            size_t cb = 0;
            if (compress_checked(v.data(), v.size(), {(uint32_t)v.size()}, comp, cb) != DecodeStatus::Ok) std::exit(1);
            write_file(gdir + "/" + name + ".raw", v.data(), v.size() * 8);
            write_file(gdir + "/" + name + ".bin", comp.data(), cb);
        };
        save_pair("bplane_f64", a);
        save_pair("narrow_f64", b);
        save_pair("dict10_f64", c);
        std::cout << "Generated v3.1 SF04 golden streams in " << gdir << "\n";
        return 0;
    }

    if (mode == "--check-golden") {
        for (const char* name : {"bplane_f64", "narrow_f64", "dict10_f64"}) {
            auto raw = read_file(gdir + "/" + name + ".raw");
            auto bin = read_file(gdir + "/" + name + ".bin");
            size_t n = raw.size() / 8;
            std::vector<double> dec(n);
            size_t out_n = 0;
            auto st = decompress_checked<double>(bin.data(), bin.size(), dec.data(), n, out_n);
            if (st != DecodeStatus::Ok || out_n != n) {
                std::cerr << "[FAIL] cross-ISA v3.1 check " << name << " st=" << (int)st << "\n";
                return 1;
            }
            assert_bit_exact(reinterpret_cast<const double*>(raw.data()), dec.data(), n, name);
        }
        std::cout << "Cross-ISA v3.1 SF04 golden check OK: " << gdir << "\n";
        return 0;
    }

    // 1. Compact DecodeWorkspace footprint check
    static_assert(DecodeContext<double>::workspace_bytes() < 450000, "DecodeWorkspace<double> too large");
    static_assert(DecodeContext<float>::workspace_bytes() < 260000, "DecodeWorkspace<float> too large");
    std::cout << "  DecodeWorkspace bytes OK (f64=" << DecodeContext<double>::workspace_bytes()
              << ", f32=" << DecodeContext<float>::workspace_bytes() << ")\n";

    // 2. Input validation & error contract (compress + decompress + Sf04Reader)
    {
        std::vector<uint8_t> comp;
        size_t cb = 123;
        double x[4] = {1.0, 2.0, 3.0, 4.0};

        // Null pointer with n > 0
        if (compress_checked<double>(nullptr, 4, {4}, comp, cb) != DecodeStatus::InvalidInput || cb != 0) return 1;
        // Empty dims with n > 0
        if (compress_checked<double>(x, 4, {}, comp, cb) != DecodeStatus::InvalidDims || cb != 0) return 1;
        // Dim product mismatch
        if (compress_checked<double>(x, 4, {3}, comp, cb) != DecodeStatus::InvalidDims || cb != 0) return 1;
        if (compress_checked<double>(x, 4, {2, 3}, comp, cb) != DecodeStatus::InvalidDims || cb != 0) return 1;
        // 4D rejected
        if (compress_checked<double>(x, 4, {1, 2, 2, 1}, comp, cb) != DecodeStatus::InvalidDims || cb != 0) return 1;
        // n == 0 with non-zero dims rejected
        if (compress_checked<double>(nullptr, 0, {4}, comp, cb) != DecodeStatus::InvalidDims || cb != 0) return 1;
        // n == 0 with {} and {0} accepted & roundtrips
        for (const std::vector<uint32_t>& zdims : {std::vector<uint32_t>{}, std::vector<uint32_t>{0}}) {
            if (compress_checked<double>(nullptr, 0, zdims, comp, cb) != DecodeStatus::Ok || cb == 0) return 1;
            double dummy = 0.0;
            size_t out_n = 99;
            if (decompress_checked<double>(comp.data(), cb, &dummy, 1, out_n) != DecodeStatus::Ok || out_n != 0) return 1;
            Sf04Reader<double> r;
            DecodeContext<double> dctx;
            if (r.open(comp.data(), cb) != DecodeStatus::Ok || r.n_elems() != 0 || r.n_tiles() != 0) return 1;
            if (r.read_range(0, 0, &dummy, 1, dctx) != DecodeStatus::Ok) return 1;
            if (r.read_range(0, 1, &dummy, 1, dctx) != DecodeStatus::InvalidDims) return 1;
        }
        // Unopened reader rejected
        Sf04Reader<double> closed_r;
        DecodeContext<double> dctx;
        if (closed_r.read_range(0, 0, x, 4, dctx) != DecodeStatus::InvalidInput) return 1;
        std::cout << "  Strict input validation & error contract OK\n";
    }

    // 3. Full 32-bit MXCSR transparency across all 5 modes & 5 codec paths (incl. OpenMP workers)
    {
        test_full_mxcsr_workload(make_dec_f32(16384), "DEC32");
        test_full_mxcsr_workload(make_dec_f64(16384), "DEC64");
        test_full_mxcsr_workload(make_f32_narrow_f64(16384, 44), "F32_NARROW");
        test_full_mxcsr_workload(make_bplane_f64(16384, 55), "BPLANE");
        test_full_mxcsr_workload(make_dict10_f64(16384, 66), "DICT10");
        std::cout << "  Full 32-bit MXCSR invariance (all 5 modes x 5 paths x caller+workers) OK\n";
    }

    // 4. Bidirectional v3.0 <-> v3.1 SF04 wire compatibility + SF03 backward compat
    {
        auto bp = make_bplane_f64(16384, 11);
        auto nar = make_f32_narrow_f64(16384, 22);
        auto d10 = make_dict10_f64(16384, 33);
        SieveStats st_bp, st_nar, st_d10;

        auto check_cross = [&](const std::vector<double>& v, SieveStats& st, const char* tag) {
            std::vector<uint8_t> c31, c30;
            size_t cb31 = 0;
            if (compress_checked(v.data(), v.size(), {(uint32_t)v.size()}, c31, cb31, SieveConfig{}, &st) != DecodeStatus::Ok) std::exit(1);
            size_t cb30 = sievefp::compress(v.data(), v.size(), {(uint32_t)v.size()}, c30);

            // Frozen v3.0 decodes v3.1 stream
            std::vector<double> d_by_30(v.size());
            size_t on30 = 0;
            if (sievefp::decompress_checked(c31.data(), cb31, d_by_30.data(), d_by_30.size(), on30) != sievefp::DecodeStatus::Ok || on30 != v.size()) {
                std::cerr << "[FAIL] v3.0 failed decoding v3.1 stream on " << tag << "\n";
                std::exit(1);
            }
            assert_bit_exact(v.data(), d_by_30.data(), v.size(), tag);

            // v3.1 decodes frozen v3.0 stream (via both decompress_checked & Sf04Reader)
            std::vector<double> d_by_31(v.size());
            size_t on31 = 0;
            if (decompress_checked(c30.data(), cb30, d_by_31.data(), d_by_31.size(), on31) != DecodeStatus::Ok || on31 != v.size()) {
                std::cerr << "[FAIL] v3.1 failed decoding v3.0 stream on " << tag << "\n";
                std::exit(1);
            }
            assert_bit_exact(v.data(), d_by_31.data(), v.size(), tag);

            Sf04Reader<double> r;
            DecodeContext<double> dctx;
            if (r.open(c30.data(), cb30) != DecodeStatus::Ok) std::exit(1);
            std::fill(d_by_31.begin(), d_by_31.end(), 0.0);
            if (r.read_full(d_by_31.data(), d_by_31.size(), on31, dctx) != DecodeStatus::Ok || on31 != v.size()) std::exit(1);
            assert_bit_exact(v.data(), d_by_31.data(), v.size(), tag);
        };

        check_cross(bp, st_bp, "bplane_f64");
        check_cross(nar, st_nar, "narrow_f64");
        check_cross(d10, st_d10, "dict10_f64");
        if (st_bp.n_bplane == 0 || st_nar.n_f32_narrow == 0 || st_d10.n_dict10 == 0) {
            std::cerr << "[FAIL] New v3 modes did not trigger in v3.1 (bp=" << st_bp.n_bplane
                      << ", nar=" << st_nar.n_f32_narrow << ", d10=" << st_d10.n_dict10 << ")\n";
            return 1;
        }
        check_backward_compat_dir("build/golden_v20");
        check_backward_compat_dir("build/golden_avx512");
        std::cout << "  Bidirectional v3.0 <-> v3.1 SF04 & SF03 backward compat OK\n";
    }

    // 5. True O(1) Sf04Reader::read_range scaling proof across 256 .. 32,768 tiles
    {
        const size_t tile_counts[] = {256, 4096, 16384, 32768};
        double med_ns[4] = {};
        for (size_t idx = 0; idx < 4; ++idx) {
            size_t nt = tile_counts[idx];
            size_t n = nt * 8192;
            std::vector<double> const_v(n, 42.25);
            std::vector<uint8_t> comp;
            size_t cb = 0;
            if (compress_checked(const_v.data(), n, {(uint32_t)n}, comp, cb) != DecodeStatus::Ok) return 1;

            Sf04Reader<double> r;
            if (r.open(comp.data(), cb) != DecodeStatus::Ok || r.n_tiles() != nt) return 1;
            DecodeContext<double> dctx;
            double out_v = 0.0;
            // Warmup context & cache
            if (r.read_range(n / 2, 1, &out_v, 1, dctx) != DecodeStatus::Ok || out_v != 42.25) return 1;

            const int ITERS = 2000;
            std::vector<double> samples(9);
            for (int rep = 0; rep < 9; ++rep) {
                auto t0 = std::chrono::steady_clock::now();
                for (int k = 0; k < ITERS; ++k) {
                    size_t pos = (size_t(k) * 8192u) % n;
                    RangeStats rs;
                    auto st = r.read_range(pos, 1, &out_v, 1, dctx, SieveConfig{}, &rs);
                    if (st != DecodeStatus::Ok || rs.n_tiles_decoded != 1) return 1;
                }
                auto t1 = std::chrono::steady_clock::now();
                samples[rep] = std::chrono::duration<double>(t1 - t0).count() * 1e9 / double(ITERS);
            }
            std::sort(samples.begin(), samples.end());
            med_ns[idx] = samples[4];
        }
        std::cout << "  Sf04Reader O(1) 1-elem const-tile read_range median ns: "
                  << "256T=" << med_ns[0] << ", 4096T=" << med_ns[1]
                  << ", 16384T=" << med_ns[2] << ", 32768T=" << med_ns[3] << "\n";
        // Under O(1) lookup, 32768 tiles should NOT blow up linearly (v3.0 was >112x slower at 32768T)
        if (med_ns[3] > med_ns[0] * 4.0 + 1500.0) {
            std::cerr << "[FAIL] Sf04Reader::read_range scaled super-constantly: " << med_ns[0] << " -> " << med_ns[3] << " ns\n";
            return 1;
        }
    }

    // 6. 2D copper-geometry cross-row minimal tile fix + 3D tight range + exhaustive layouts
    {
        // 6a. Exact copper_d2x geometry [83, 1077290] synthetic test -> verify <= 82 tiles on 10,000-elem row wrap!
        {
            const uint32_t ny = 83, nx = 1077290;
            const size_t n = size_t(ny) * size_t(nx);
            std::vector<float> grid(n, 3.5f);
            // Put distinct deterministic markers around row boundaries
            for (size_t r = 1; r < ny; ++r) {
                for (size_t k = 0; k < 6000; ++k) {
                    grid[r * nx - 1 - k] = float(r) + float(k) * 0.001f;
                    grid[r * nx + k] = -float(r) - float(k) * 0.001f;
                }
            }
            std::vector<uint8_t> comp;
            size_t cb = 0;
            if (compress_parallel_checked(grid.data(), n, {ny, nx}, comp, cb, 4) != DecodeStatus::Ok) return 1;
            Sf04Reader<float> reader;
            if (reader.open(comp.data(), cb) != DecodeStatus::Ok) return 1;
            DecodeContext<float> dctx;
            std::vector<float> qbuf(10000);
            for (size_t row : {size_t(1), size_t(2), size_t(10), size_t(63), size_t(64), size_t(65), size_t(82)}) {
                size_t start = row * nx - 5000;
                RangeStats rs;
                if (reader.read_range(start, 10000, qbuf.data(), 10000, dctx, SieveConfig{}, &rs) != DecodeStatus::Ok) return 1;
                assert_bit_exact(grid.data() + start, qbuf.data(), 10000, "copper_wrap");
                if (rs.n_tiles_decoded > 82) {
                    std::cerr << "[FAIL] 2D row wrap decoded " << rs.n_tiles_decoded << " tiles on row=" << row << " (expected <= 82)\n";
                    return 1;
                }
            }
            std::cout << "  2D copper [83, 1077290] row-wrap fix OK (decoded <= 82 tiles vs 8417 in v3.0)\n";
        }

        // 6b. Exhaustive 1D, 2D col_demux, 2D tiled, 3D (including z-slice wrap & edge lengths)
        struct LayoutCase { std::string name; std::vector<uint32_t> dims; size_t n; };
        std::vector<LayoutCase> cases = {
            {"1D_edge1",    {1},              1},
            {"1D_edge8193", {8193},           8193},
            {"1D_large",    {65543},          65543},
            {"2D_col_demux",{20000, 5},       100000},
            {"2D_tiled",    {257, 300},       77100},
            {"2D_wide",     {70, 2000},       140000},
            {"3D_box",      {65, 33, 35},     75075},
            {"3D_slab_wrap",{34, 48, 64},     104448},
        };
        std::mt19937_64 rng(777);
        for (const auto& lc : cases) {
            auto src = make_f32_narrow_f64(lc.n, 1000 + lc.n);
            std::vector<uint8_t> ref_c;
            size_t ref_cb = 0;
            if (compress_parallel_checked(src.data(), lc.n, lc.dims, ref_c, ref_cb, 1) != DecodeStatus::Ok) return 1;

            for (int nt : {2, 4, 8, 16}) {
                std::vector<uint8_t> c_nt;
                size_t cb_nt = 0;
                if (compress_parallel_checked(src.data(), lc.n, lc.dims, c_nt, cb_nt, nt) != DecodeStatus::Ok) return 1;
                if (cb_nt != ref_cb || std::memcmp(c_nt.data(), ref_c.data(), ref_cb) != 0) {
                    std::cerr << "[FAIL] Parallel determinism mismatch on " << lc.name << " nt=" << nt << "\n";
                    return 1;
                }
                std::vector<double> d_nt(lc.n);
                size_t on = 0;
                if (decompress_parallel_checked(c_nt.data(), cb_nt, d_nt.data(), lc.n, on, nt) != DecodeStatus::Ok || on != lc.n) return 1;
                assert_bit_exact(src.data(), d_nt.data(), lc.n, lc.name.c_str());
            }

            Sf04Reader<double> reader;
            if (reader.open(ref_c.data(), ref_cb) != DecodeStatus::Ok) return 1;
            DecodeContext<double> dctx;
            const size_t q_sizes[] = {1, 17, 100, 1500, 8192};
            std::vector<double> qbuf;
            for (int qi = 0; qi < 100; ++qi) {
                size_t cnt = std::min(q_sizes[qi % 5], lc.n);
                size_t start = (lc.n == cnt) ? 0 : (rng() % (lc.n - cnt + 1));
                qbuf.resize(cnt);
                if (reader.read_range(start, cnt, qbuf.data(), cnt, dctx) != DecodeStatus::Ok) return 1;
                assert_bit_exact(src.data() + start, qbuf.data(), cnt, lc.name.c_str());
            }

            // Explicit z-slice wrap check on 3D_slab_wrap
            if (lc.name == "3D_slab_wrap") {
                size_t stride_z = 48u * 64u;
                size_t start = stride_z - 10;
                size_t cnt = 20;
                qbuf.resize(cnt);
                RangeStats rs;
                if (reader.read_range(start, cnt, qbuf.data(), cnt, dctx, SieveConfig{}, &rs) != DecodeStatus::Ok) return 1;
                assert_bit_exact(src.data() + start, qbuf.data(), cnt, "3D_z_wrap");
                if (rs.n_tiles_decoded != 2) {
                    std::cerr << "[FAIL] 3D z-slice wrap decoded " << rs.n_tiles_decoded << " tiles (expected 2)\n";
                    return 1;
                }
            }
        }
        std::cout << "  Parallel determinism (1..16T) & exhaustive 1D/2D/3D minimal range queries OK\n";
    }

    // 7. Truncation & 10,000-trial fuzzing on SF04
    {
        auto mix = make_f32_narrow_f64(16384, 999);
        for (size_t i = 8192; i < 16384; ++i) mix[i] = double(i % 350) + 0.5;
        std::vector<uint8_t> comp;
        size_t cb = 0;
        if (compress_checked(mix.data(), mix.size(), {16384}, comp, cb) != DecodeStatus::Ok) return 1;
        std::vector<double> dec(mix.size());
        size_t on = 0;

        for (size_t trunc = 0; trunc < cb; trunc += (trunc < 128 ? 1 : 97)) {
            if (decompress_checked(comp.data(), trunc, dec.data(), dec.size(), on) == DecodeStatus::Ok) return 1;
            Sf04Reader<double> r;
            if (r.open(comp.data(), trunc) == DecodeStatus::Ok) return 1;
        }

        std::mt19937_64 rng(2026);
        int fuzz_trials = 10000;
#if defined(__SANITIZE_ADDRESS__)
        fuzz_trials = 2500;
#elif defined(__has_feature)
#  if __has_feature(address_sanitizer)
        fuzz_trials = 2500;
#  endif
#endif
        DecodeContext<double> dctx;
        for (int t = 0; t < fuzz_trials; ++t) {
            std::vector<uint8_t> mut(comp.data(), comp.data() + cb);
            int n_flips = 1 + int(rng() % 3);
            for (int k = 0; k < n_flips; ++k) {
                size_t p = rng() % cb;
                mut[p] ^= uint8_t(1u + (rng() % 255u));
            }
            (void)decompress_checked(mut.data(), mut.size(), dec.data(), dec.size(), on, SieveConfig{}, nullptr, &dctx);
            double q[16];
            (void)decompress_range_checked(mut.data(), mut.size(), 100, 16, q, 16);
        }
        std::cout << "  Prefix truncation & " << fuzz_trials << "-trial fuzzing OK\n";
    }

    // 8. P0-A Regression: 64-bit unsigned tile-count overflow on crafted SF04 & SF03 headers + MXCSR sticky/unmasked
    {
        auto make_crafted_sf04_1d = [](uint64_t n_elems, uint64_t raw_ntiles) {
            std::vector<uint8_t> buf(40, 0);
            std::memcpy(buf.data(), "SF04", 4);
            buf[4] = 1; // f64
            buf[5] = 1; // ndims = 1
            buf[6] = 0; // stream_flags = 0
            buf[7] = 0;
            std::memcpy(buf.data() + 8, &n_elems, 8);
            uint32_t dim0 = 0;
            std::memcpy(buf.data() + 16, &dim0, 4);
            uint64_t off0 = 20; // hdr_size
            std::memcpy(buf.data() + 20, &off0, 8);
            std::memcpy(buf.data() + 28, &raw_ntiles, 8);
            std::memcpy(buf.data() + 36, "S4IX", 4);
            return buf;
        };

        const uint64_t poison_nelems[] = {
            std::numeric_limits<uint64_t>::max() - 8191ULL,
            std::numeric_limits<uint64_t>::max() - 8190ULL,
            std::numeric_limits<uint64_t>::max() - 1ULL,
            std::numeric_limits<uint64_t>::max()
        };
        double out1 = 0.0;
        size_t out_n = 0;
        for (uint64_t ne : poison_nelems) {
            auto bad = make_crafted_sf04_1d(ne, 0ULL);
            Sf04Reader<double> r;
            if (r.open(bad.data(), bad.size()) != DecodeStatus::CorruptStream) {
                std::cerr << "[FAIL] P0-A crafted SF04 open accepted n_elems=" << ne << "\n";
                return 1;
            }
            if (decompress_range_checked<double>(bad.data(), bad.size(), 8192, 1, &out1, 1) != DecodeStatus::CorruptStream) {
                std::cerr << "[FAIL] P0-A crafted SF04 read_range did not reject n_elems=" << ne << "\n";
                return 1;
            }
            if (decompress_checked<double>(bad.data(), bad.size(), &out1, std::numeric_limits<size_t>::max(), out_n) != DecodeStatus::CorruptStream) {
                std::cerr << "[FAIL] P0-A crafted SF04 decompress did not reject n_elems=" << ne << "\n";
                return 1;
            }
        }

        // Crafted 20-byte legacy SF03 header with n_elems = UINT64_MAX must fail cleanly without OOM
        {
            std::vector<uint8_t> bad3(20, 0);
            std::memcpy(bad3.data(), "SF03", 4);
            bad3[4] = 1; // f64
            bad3[5] = 1; // 1D
            uint64_t ne = std::numeric_limits<uint64_t>::max();
            std::memcpy(bad3.data() + 8, &ne, 8);
            if (decompress_checked<double>(bad3.data(), bad3.size(), &out1, std::numeric_limits<size_t>::max(), out_n) != DecodeStatus::TruncatedInput) {
                std::cerr << "[FAIL] Crafted SF03 n_elems=UINT64_MAX was not rejected cleanly\n";
                return 1;
            }
        }

        // Extra MXCSR sticky-flag & unmasked-exception caller invariance checks on reader & parallel paths
        {
            auto v = make_dec_f64(16384);
            const uint32_t orig_mxcsr = _mm_getcsr();
            const uint32_t stress_mxcsrs[] = {0x1FBFu, 0x3FA5u, 0xBFFFu, 0x0000u};
            for (uint32_t m : stress_mxcsrs) {
                _mm_setcsr(m);
                std::vector<uint8_t> comp;
                size_t cb = 0;
                if (compress_parallel_checked(v.data(), v.size(), {(uint32_t)v.size()}, comp, cb, 4) != DecodeStatus::Ok) {
                    _mm_setcsr(orig_mxcsr);
                    return 1;
                }
                if (_mm_getcsr() != m) {
                    _mm_setcsr(orig_mxcsr);
                    std::cerr << "[FAIL] MXCSR drifted after compress_parallel_checked: expected 0x"
                              << std::hex << m << " got 0x" << _mm_getcsr() << std::dec << "\n";
                    return 1;
                }
                Sf04Reader<double> r;
                if (r.open(comp.data(), cb) != DecodeStatus::Ok) { _mm_setcsr(orig_mxcsr); return 1; }
                DecodeContext<double> dctx;
                std::vector<double> dec(v.size());
                size_t on = 0;
                if (r.read_full(dec.data(), dec.size(), on, dctx) != DecodeStatus::Ok || on != v.size()) { _mm_setcsr(orig_mxcsr); return 1; }
                if (_mm_getcsr() != m) { _mm_setcsr(orig_mxcsr); std::cerr << "[FAIL] MXCSR drifted after read_full\n"; return 1; }
                if (r.read_full_parallel(dec.data(), dec.size(), on, 4) != DecodeStatus::Ok || on != v.size()) { _mm_setcsr(orig_mxcsr); return 1; }
                if (_mm_getcsr() != m) { _mm_setcsr(orig_mxcsr); std::cerr << "[FAIL] MXCSR drifted after read_full_parallel\n"; return 1; }
                double q16[16];
                if (r.read_range(123, 16, q16, 16, dctx) != DecodeStatus::Ok) { _mm_setcsr(orig_mxcsr); return 1; }
                if (_mm_getcsr() != m) { _mm_setcsr(orig_mxcsr); std::cerr << "[FAIL] MXCSR drifted after read_range\n"; return 1; }
                assert_bit_exact(v.data() + 123, q16, 16, "mxcsr_stress_ra");
            }
            _mm_setcsr(orig_mxcsr);
        }
        std::cout << "  P0-A 64-bit tile-count overflow regression & sticky/unmasked MXCSR OK\n";
    }

    std::cout << "ALL SIEVEFP-V3.1.1 CONTRACT & SAFETY TESTS PASSED!\n";
    return 0;
}
