# SieveFP: Recovering Compression Efficiency in Independently Decodable Floating-Point Tiles

Public research artifact for the IEEE Transactions on Parallel and Distributed Systems (TPDS) manuscript:

> **SieveFP: Recovering Compression Efficiency in Independently Decodable Floating-Point Tiles**
> Xiaoang Ge\*, Ziang Chen†, and Qijia Wang†
> (\* Corresponding author; † Co-second authors, equal contribution)

## Overview

SieveFP compresses floating-point fields and narrow table columns into independently decodable tiles of at most 8,192 values (`SF04` wire format). By preserving multidimensional array shape (or demultiplexing narrow matrices by column) and selecting a bit-exact reversible representation per tile while keeping restart boundaries fixed, SieveFP explores the systems-level Pareto frontier across compression ratio, multicore parallel decoding throughput, local storage I/O time, and selective indexed access.

This repository packages the frozen SieveFP v3.1 and v3.1.1 header-only C++ implementations, contract tests, portable evaluation drivers, recorded measurements, analysis scripts, the matched-tile EPYC (`SF04` vs. indexed Pcodec L8) benchmark kit and logs, and the offline arithmetic replay supplement.

## Repository Layout

| Path | Contents |
|---|---|
| `src/sievefp_v311/` | Frozen SieveFP v3.1.1 (`SF04`) codec headers (`sieve_codec.hpp`, `sieve_bitpack.hpp`, `sieve_rans.hpp`; hashes pinned in `FROZEN_V311_MANIFEST.json`) |
| `src/sievefp_v31/` | Frozen SieveFP v3.1 (`SF04`) codec headers (hashes pinned in `FROZEN_V31_MANIFEST.json`) |
| `src/test_v31*_contract_and_safety.cpp` | Determinism, framing, MXCSR state, and contract verification tests |
| `supplement/` | Offline arithmetic replay package matching `SieveFP-TPDS-Supplement.zip` (`README.md`, `measurements.json`, `dataset_sha256_all50.csv`, `replay.py`) |
| `review/` | Portable evaluation harnesses and recorded results (`access`, `backend`, `cloud`, `gates`, `granularity`, `modern`, `storage`, `threads`) |
| `results/` | Recorded per-input measurements across 44/46/50 arrays, EPYC 9K65 scaling (`epyc9k65_128t/`), and EPYC scheduling/batch runs (`epyc_supplement/`) |
| `matched_epyc/` | Matched `SF04`-tile EPYC 64-thread benchmark driver (`driver/`, without vendored crates; uses `src/sievefp_v311/` and `pco_bench/Cargo.lock`) and recorded measurements (`results/`) for Table XI |
| `scripts/` | Analysis and figure scripts (`summarize_tpds_revision_results.py`, `plot_v31_tpds_figures.py`, `plot_tpds_rev_fig4.py`, `plot_tpds_sensitivity.py`) |
| `data/` | Dataset manifests and specs only (`external_ood/`, `blind_v3/`, `fresh_ood_v311/`); raw arrays are **not** redistributed |
| `FROZEN_*.json`, `SPLIT_PREREGISTRATION*.json` | Frozen codec checksum manifests and preregistered benchmark splits |

## Quick Offline Verification (No Datasets or Compilers Needed)

With Python 3.11+ (standard library only):

```bash
# 1. Verify selected manuscript statistics via the standalone supplement replay
python -I -B supplement/replay.py

# 2. Recompute the comprehensive multi-cohort summary from recorded measurements
python -B scripts/summarize_tpds_revision_results.py --json
```

Notes on `supplement/replay.py`:
- `Balanced NVMe rerun (Table IX)` recomputes the six-order balanced local NVMe evaluation reported in Table IX (`430.567` vs. `521.162` ms, 17.4% reduction, 5/7 wins).
- `Earlier NVMe pilot, not reported in the manuscript` is retained in `measurements.json` for transparency and explicitly labelled as excluded from the manuscript.
- `matched_epyc/results/` contains the verified 64-thread matched-tile EPYC session (`17.212` vs. `3.294` GB/s encode; `67.330` vs. `23.762` GB/s decode). Original tarball SHA-256 checksums are recorded in `matched_epyc/ARCHIVE_SHA256.txt`.

## Rebuilding Benchmarks and Source Datasets

1. **Third-party source arrays (not redistributed):** All 50 benchmark floating-point arrays (46 original arrays including two sparse exclusions + 4 later out-of-distribution arrays) belong to their respective upstream public collections (FCBench, Public BI Benchmark, SDRBench, LIGO GWOSC, UCI ML Repository, and Copernicus DEM) and must be obtained directly under their upstream terms of use. See `supplement/dataset_sha256_all50.csv` and `supplement/README.md` for dimensions, data types, unpacked byte counts, SHA-256 digests, and preparation notes.
2. **Matched-tile EPYC driver (`matched_epyc/driver/`):** To rebuild the matched `SF04` vs. indexed Pcodec L8 benchmark on Linux x86-64, copy `src/sievefp_v311/` into `matched_epyc/driver/src/sievefp_v311/` and fetch the pinned Rust dependencies in `matched_epyc/driver/pco_bench/Cargo.lock` with Cargo (`pco` 1.1.0), then follow `matched_epyc/driver/README.md`.
3. **Evaluation harnesses (`review/`):** See each subdirectory's `README.md` for compiler flags (C++20, OpenMP, Rust/Cargo) and external baseline library requirements (e.g., Zstandard 1.5.5, Pcodec 1.1.0, FPcompress, ALP, ndzip, ZFP, pFPC). Hardware throughput results depend on host architecture, memory bandwidth, and runtime environment.

## License

Original SieveFP code, scripts, and documentation in this repository are licensed under the **MIT + NO CLAUDE License (MITNC-1.0)** (`LicenseRef-MITNC-1.0`); see [`LICENSE`](LICENSE). Third-party files and referenced upstream libraries (such as Zstandard, xxHash, Pcodec, and upstream benchmark datasets) remain subject to their respective licenses (e.g., `matched_epyc/driver/ZSTD-LICENSE`).
