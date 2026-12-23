# SieveFP: selected results and input inventory (supplementary material)

Supplement to "SieveFP: Recovering Compression Efficiency in Independently Decodable Floating-Point Tiles", submitted to IEEE Transactions on Parallel and Distributed Systems.

## Scope

This package lets a reader recompute selected statistics reported in the manuscript from recorded per-input measurements. It is an arithmetic replay, not a full reproduction package: it does not contain the SieveFP codec, the baseline implementations, the benchmark drivers or the source arrays, and it runs no benchmarks.

## Usage

Extract all files into one directory and run

    python -I -B replay.py

with Python 3.11 or later, without optimization flags. The script uses only the standard library, reads only the local files, makes no network calls, and stops with an assertion error if a checked count does not match.

## Files

| File | Content |
|---|---|
| `measurements.json` | Recorded compressed lengths and timings for the comparisons listed below |
| `replay.py` | Standard-library script that recomputes the listed statistics |
| `dataset_sha256_all50.csv` | Inventory of the 46 original arrays (including two sparse exclusions) and four later arrays: suite, type, dimensions, unpacked size, SHA-256 and upstream source |

## Manuscript statements recomputed by `replay.py`

| Output line | Manuscript location | Expected values |
|---|---|---|
| `F4 vs F2 44` | Abstract; Section VI-A; Table I | 43/44 wins; 4,840,916,848 to 3,445,097,614 bytes (28.8%); GeoCR ratio 1.321 (1.198 to 1.457) |
| `F7 vs F4 44` | Section VI-A | F7 smaller on 29/44 inputs; GeoCR ratio 0.999 (0.984 to 1.014) |
| `F4 vs F2 22` | Section VI-A | External-22: 22/22 wins, 21.0% saving |
| `F2 F4 F7 rates` | Abstract; Section VI-A; Table I | Median single-thread encode 0.808, 0.392, 0.692 GB/s; decode 2.610, 2.415, 2.789 GB/s |
| `SieveFP_v311 vs Pcodec_L8 44` | Section VII-B; Table VII | 22/22 split; AggCR 2.512 vs 2.282 |
| `SieveFP_v311 vs Pcodec_L8_8K 44` | Abstract; Section VII-B | Shaped SieveFP wins 26/44 against indexed linear Pcodec |
| `SieveFP_flat vs Pcodec_L8_8K 44` | Abstract; Section VII-B; Conclusion | Identical linear partitions: 15/44 wins; AggCR 2.092 vs 2.215; GeoCR ratio 0.961 (0.918 to 1.007) |
| `FPcompress_*` | Section VII-B; Table VII | SieveFP smaller on all 44 and all four later inputs |
| `F7 vs pFPC_*` | Section VII-A | 23/23 wins; AggCR 2.927 vs 1.411 and 1.412 |
| `S1 vs SharedLayout_BS_Zstd3_4M` | Section VII-C | Four later inputs: 4/4 wins, AggCR 2.238 vs 1.328; without YearMSD 3/3 |
| `Balanced NVMe rerun (Table IX)` | Abstract; Section VIII-E; Table IX | Summed medians 633.365 (raw), 430.567 (SieveFP) and 521.162 ms (64 KiB BS); SieveFP 5/7 inputs; 29/42 same-round wins; 17.4% reduction |
| `server bs64`, `server v311` | Abstract; Section VIII-B; Table X | 64-thread batch decode 100.15 and 93.61 GB/s |
| `matched pco_matched`, `matched sf04` | Abstract; Section VIII-C; Table XI | Matched SF04 tiles: encode 3.294 vs 17.212 GB/s, decode 23.762 vs 67.330 GB/s |

The aggregate compression ratios in Table X (3.410 and 2.191) and the random-access results (Table XIII, Fig. 9) are not recomputed by this package.

## Notes on individual record groups

- `main` covers the 44 non-sparse arrays. F2, F4 and F7 store [compressed bytes, median encode seconds, median decode seconds]; other method fields are compressed bytes. A win means strictly fewer bytes for the first method. Log-ratio intervals use the two-sided 95% Student quantile with 43 degrees of freedom. The 23 applicable pFPC inputs use the F7 lengths shared with SF04.
- `fresh` covers the four later inputs. S1 disables BP, D10 and narrowing. `Pcodec_L8` is whole-array; `Pcodec_L8_8K` uses indexed linear partitions of 8,192 values, and only `SieveFP_flat` matches that partition. Shape-preserving runs use `SieveFP_v311`.
- `balanced` contains end-to-end nanoseconds for the balanced local NVMe rerun reported in Table IX: seven inputs, 16 threads, raw/SF04/64 KiB BS files, six read orders per input after a warm-up round (round 0, excluded by the script).
- `original` contains an earlier local NVMe pilot (three SF04 and three BS elapsed-time series per input, in seconds) whose file histories were not balanced. **It is not reported in the manuscript**, which uses only the balanced rerun. It is retained for transparency and printed on a separately labelled line.
- `server` records per-input median nanoseconds from the 64-thread comparison in Table X.
- `matched` contains the individual timed 64-thread rounds on the same seven inputs with matched SF04 tile membership (Table XI). Pcodec timing includes gather, independent streams, directory, assembly, parsing and scatter. The batch rate divides total raw bytes by the sum of within-input medians. Tables X and XI come from different guests and sessions, so a difference between them cannot be attributed to the codec alone.

## Input data

`dataset_sha256_all50.csv` identifies each input; the arrays themselves are not redistributed here. Obtain them from the listed upstream sources and follow their terms of use. Hashes apply to unpacked, headerless arrays; remote versions and preprocessing may differ. For the four later inputs use little-endian row-major data from H1 strain (f64), complete rows of the seven household measurements (f64), one unresampled DEM band (f32), and the 90 non-year YearMSD columns (f64). Rent, EXAALT xx/zz and QMCPACK einspline may require separately prepared arrays. Verify input sizes and hashes before interpreting a rerun.
