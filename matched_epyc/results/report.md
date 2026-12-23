# SieveFP matched-layout timing report

- Mode: **full**
- Seed: `20261216`; warm-up: 1 full encode/decode per method (excluded); measured repeats: **7**, method order randomly shuffled within every round and dataset x thread group.
- Datasets: 7; total raw bytes: 3,001,926,056.
- Methods: `sf04` = SieveFP v3.1.1/SF04 (dims supplied, OpenMP); `pco_matched` = indexed Pcodec 1.1.0 L8 on the identical SF04 tile plan (timed encode includes tile gather, per-tile standalone streams, 24+8T directory and frame assembly; timed decode includes directory parsing, decoding and scatter).
- Validation: all records `exact=true`; compressed lengths and fingerprints identical across warm-up, repeats and thread counts; reference SF04/PCO lengths matched.

## Aggregate by thread count

| Threads | Method | Compressed bytes | AggCR | Batch enc (GB/s) | Batch dec (GB/s) | Median-dataset enc (GB/s) | Median-dataset dec (GB/s) |
|---:|---|---:|---:|---:|---:|---:|---:|
| 1 | SieveFP (SF04) | 880,442,375 | 3.4096 | 0.539 | 2.147 | 0.621 | 2.362 |
| 1 | Indexed Pcodec L8 (matched tiles) | 907,864,012 | 3.3066 | 0.094 | 0.992 | 0.110 | 0.846 |
| 16 | SieveFP (SF04) | 880,442,375 | 3.4096 | 7.226 | 29.518 | 7.780 | 34.286 |
| 16 | Indexed Pcodec L8 (matched tiles) | 907,864,012 | 3.3066 | 1.440 | 7.329 | 1.623 | 11.541 |
| 64 | SieveFP (SF04) | 880,442,375 | 3.4096 | 17.212 | 67.330 | 17.043 | 64.563 |
| 64 | Indexed Pcodec L8 (matched tiles) | 907,864,012 | 3.3066 | 3.294 | 23.762 | 3.558 | 34.733 |

Batch rates use total raw bytes divided by the sum of per-dataset median times; median-dataset rates take the median of per-dataset rates.

## Paired ratios (SieveFP vs matched Pcodec L8)

| Threads | SF04 total bytes saved vs PCO | SF04 encode speed / PCO | SF04 decode speed / PCO |
|---:|---:|---:|---:|
| 1 | 3.02% | 5.711x | 2.164x |
| 16 | 3.02% | 5.019x | 4.028x |
| 64 | 3.02% | 5.225x | 2.834x |

## Per-dataset detail, 1 thread(s)

| Dataset | SieveFP (SF04) MB | SieveFP (SF04) enc | SieveFP (SF04) dec | Indexed Pcodec L8 (matched tiles) MB | Indexed Pcodec L8 (matched tiles) enc | Indexed Pcodec L8 (matched tiles) dec |
|---|---:|---:|---:|---:|---:|---:|
| astro_mhd_f64 | 14.877 | 3.844 | 10.011 | 15.562 | 0.833 | 4.980 |
| msg_bt_f64 | 199.807 | 0.842 | 2.627 | 206.394 | 0.110 | 1.433 |
| nyc_taxi2015_f64 | 159.093 | 0.299 | 1.382 | 142.715 | 0.117 | 0.846 |
| blind3_sci_copper_d2x_f32 | 164.450 | 0.621 | 2.362 | 190.570 | 0.055 | 0.783 |
| wave_f32 | 188.270 | 0.629 | 1.726 | 210.587 | 0.051 | 0.769 |
| db_food_f64 | 16.379 | 0.339 | 3.193 | 14.169 | 0.112 | 1.782 |
| hdr_night_f32 | 137.566 | 0.460 | 2.151 | 127.868 | 0.100 | 0.759 |

Throughputs are decimal GB/s; MB is 10^6 bytes. Values are medians of the measured rounds.

## Per-dataset detail, 16 thread(s)

| Dataset | SieveFP (SF04) MB | SieveFP (SF04) enc | SieveFP (SF04) dec | Indexed Pcodec L8 (matched tiles) MB | Indexed Pcodec L8 (matched tiles) enc | Indexed Pcodec L8 (matched tiles) dec |
|---|---:|---:|---:|---:|---:|---:|
| astro_mhd_f64 | 14.877 | 45.915 | 67.086 | 15.562 | 12.343 | 33.665 |
| msg_bt_f64 | 199.807 | 8.154 | 35.906 | 206.394 | 1.623 | 21.617 |
| nyc_taxi2015_f64 | 159.093 | 4.382 | 19.933 | 142.715 | 1.797 | 3.122 |
| blind3_sci_copper_d2x_f32 | 164.450 | 7.780 | 34.286 | 190.570 | 0.851 | 11.541 |
| wave_f32 | 188.270 | 7.941 | 24.773 | 210.587 | 0.788 | 7.650 |
| db_food_f64 | 16.379 | 3.874 | 40.073 | 14.169 | 1.680 | 26.664 |
| hdr_night_f32 | 137.566 | 6.424 | 31.323 | 127.868 | 1.524 | 10.838 |

Throughputs are decimal GB/s; MB is 10^6 bytes. Values are medians of the measured rounds.

## Per-dataset detail, 64 thread(s)

| Dataset | SieveFP (SF04) MB | SieveFP (SF04) enc | SieveFP (SF04) dec | Indexed Pcodec L8 (matched tiles) MB | Indexed Pcodec L8 (matched tiles) enc | Indexed Pcodec L8 (matched tiles) dec |
|---|---:|---:|---:|---:|---:|---:|
| astro_mhd_f64 | 14.877 | 80.098 | 115.248 | 15.562 | 28.158 | 82.630 |
| msg_bt_f64 | 199.807 | 13.408 | 64.563 | 206.394 | 3.552 | 57.103 |
| nyc_taxi2015_f64 | 159.093 | 11.439 | 50.061 | 142.715 | 4.207 | 11.271 |
| blind3_sci_copper_d2x_f32 | 164.450 | 17.043 | 71.417 | 190.570 | 1.941 | 34.733 |
| wave_f32 | 188.270 | 17.884 | 60.998 | 210.587 | 1.777 | 24.103 |
| db_food_f64 | 16.379 | 9.055 | 63.627 | 14.169 | 3.558 | 58.462 |
| hdr_night_f32 | 137.566 | 18.095 | 76.985 | 127.868 | 3.604 | 29.168 |

Throughputs are decimal GB/s; MB is 10^6 bytes. Values are medians of the measured rounds.
