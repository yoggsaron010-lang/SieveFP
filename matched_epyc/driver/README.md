# SieveFP vs matched-tile Pcodec timing kit (seven EPYC arrays, two methods only)

Ubuntu 24.04 x86-64 with at least 64 schedulable CPUs (the protocol tests 1, 16 and 64 threads), at least 12 GiB available memory and 2 GiB free disk after data extraction. Expected tools: Python 3.10+, a C++20 compiler with OpenMP (Clang 18 or GCC) and `-march=native`, `zstd`, tar, coreutils and util-linux, plus Cargo/Rust with `rustc` for the vendored `pco` 1.1.0 worker. The Rust build is offline: `pco_bench/.cargo/config.toml` points at `pco_bench/vendor` and `Cargo.lock` pins all crates. No installer or network call is embedded. Run as an unprivileged user on approved private compute.

This kit runs **only** the SieveFP (`sf04`) and matched-tile indexed Pcodec L8 (`pco_matched`) comparison. No ByteSplit/Zstd, FPcompress, v3.1, storage or scheduling experiments are included.

## Launch

Transfer the two archives and `SHA256SUMS` to a new private directory. Verify the digests before extraction. Never overlay a prior session. From that directory:

```sh
sha256sum -c SHA256SUMS
tar -xzf sievefp_cloud_sf_pco.tar.gz
cd sievefp_cloud_sf_pco
bash start.sh prepare
# Only after checking the smoke output, host CPU quota, memory and affinity:
bash start.sh run
```

To resume after an interruption on the same boot and directory, run `bash start.sh run` again. Do not recompile or move inputs between attempts. Completed dataset x thread groups are validated and skipped; an incomplete group is rerun from its start. Every method call is verified byte-for-byte before its record is accepted; any failure is fatal, not an excluded sample. `bash start.sh verify` re-runs the offline report without measuring.

The last command writes `../sievefp_matched_results.tar.gz` and its `.sha256` (outputs, metadata, build record and source; not the arrays). Check its digest after retrieval, extract to a clean directory and run `python3 -B report.py out` there. Do not release or delete the instance automatically.

## Measurement contract

- Seven historic arrays (3,001,926,056 bytes); `start.sh prepare` verifies the archive digest and every array SHA-256, byte length and shape against `inputs.json`.
- Methods:
  - `sf04`: frozen SieveFP v3.1.1/SF04 default, supplied dimensions, `compress_parallel_checked` / `decompress_parallel_checked` with OpenMP (`OMP_PROC_BIND=close`, passive wait).
  - `pco_matched`: Pcodec 1.1.0 at level 8 on the **identical SF04 tile plan** exported by `review/matched/plan.cpp` (PR #1 logic). One independent standalone stream per tile, directory of two LE u64 counts and `T+1` LE u64 absolute offsets (`24+8T` bytes, included in compressed length). The timed encode interval includes gathering each tile's words in SF04 order, per-tile level-8 stream compression, directory construction and final frame assembly. The timed decode interval includes directory parsing, per-tile decompression and scattering back to row-major order. Verification and hashing are outside both timed intervals.
- For each dataset x thread-count group, two persistent worker processes load the array and allocate buffers once. One warm-up encode/decode pair per method (random order) is discarded. Then 7 measured rounds (configurable 5-7) each run both methods exactly once in a fresh uniformly shuffled method order (seed `20261216`; full schedules are recorded in `plan.json`). Warm-up and measured results must have identical compressed length and fingerprint for each dataset/method, including across thread counts 1/16/64.
- Each worker measures its own codec call with a monotonic clock; all timings include the codec's internal work and worker team synchronization, not input reads, process startup, result verification, fingerprinting or reporting.
- The reference sizes in `inputs.json` come from the merged PR #1 size run (`pco_bytes` for the 5 multidimensional inputs) and the 8,192-element vector runs in `review/modern/summary.json` (`msg_bt_f64`, `db_food_f64`); `sf_bytes` is the frozen v3.1.1 shaped length. `report.py out` requires every SF04 and matched PCO frame length to equal these references on all rounds and thread counts, and requires all tile counts, demultiplexing flags and byte-order flags from `plan` to match the references. All seven inputs have `bswap=false`.
- `report.py` writes `out/summary.json`, `out/medians.csv`, `out/rounds.csv` and `out/report.md`. Batch GB/s = total raw bytes / sum of per-dataset median times; median-dataset GB/s = median of per-dataset `raw / median time`. MB in the report is decimal.

## Scope notes

- This kit measures only the two-method matched-layout comparison on the seven EPYC arrays.
- NVMe end-to-end read + decode is not in this kit.
- Pcodec is tile-parallel here: the worker uses a persistent thread pool with dynamic tile scheduling; each tile's standalone L8 stream is independent, so 16/64-thread timings parallelize gather, stream compression/decompression and scatter across workers.
- `pco_matched` covers the non-byte-swapped interpretation only (`bswap=false` is asserted for every input).
