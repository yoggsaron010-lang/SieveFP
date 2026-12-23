# Balanced direct read and decode on Windows

Run `python -B review/storage/run.py` from the lab root with LLVM-MinGW g++, OpenMP, the local arrays and `build/libzstd_asm_mt.a`. Each input is tested with 16 threads after writing, flushing and closing three new files (raw, SF04 and BS + Zstd-3 at 64 KiB). For each input, warm each path once, then shuffle the six permutations using seed 20260712. Time synchronous unbuffered open/read/close followed by decode; verify every output byte outside the timer. The CSV includes warm-ups as round zero. Aggregate times are sums of per-input medians. The write order is fixed and controller cache state is unknown. Do not interpret the measurements as device-cold reads. Regeneration replaces the local CSV and JSON, not the manuscript tables.

## Windows 本机直接读取后解码复验

在项目根运行 `python -B review/storage/run.py`。需要 Windows、LLVM-MinGW g++、OpenMP、本地数据及 `build/libzstd_asm_mt.a`。脚本以 `msvcrt.locking` 非阻塞独占 `build/tpds_timing.lock` 第一个字节，最多等 240 秒；编译、准备、所有计时和逐集清理都在锁内，finally 解锁。仅与遵循该锁的进程互斥。

从 `src/bench_tpds_e2e_storage_io.cpp` 提取 main 前的原内核与 NT=16、七集定义到 `build/review_storage/original.inc`。每集一个进程，重新压缩；raw、SF04、BSZstd3-64K 依次在同一新临时目录以 CREATE_NEW、WriteFile、FlushFileBuffers、CloseHandle 写入精确长度，各一份，集结束清除。写入、准备、输出缓冲填充及全字节 memcmp 不计时。三路各先跑一次（第 0 轮），再用 Python Random(20260712) 按集连续洗牌六种排列，每种一次，每路径在每一位置出现两次。每次用原 Win32 NO_BUFFERING | SEQUENTIAL_SCAN 内核打开、同步读、关闭，压缩路径随后立即解码，不重叠。每次输出均与原始输入全长比较，失败停止。

`raw.csv` 按执行顺序列出 21 次预热和 126 次正式测量，position 从 1 起，exact=1 表示一致。`summary.json` 含编译参数、环境、逐集读/解码/端到端时间（ns）、与 `results/v311_e2e_storage_io.json` 长度差、有效吞吐及耗时比。六次正式端到端时间取中间两值平均，再跨集相加；读与解码分项各自取中位数，二者相加不必等于端到端。吞吐以原始字节计，十进制 GB/s。

## 本次端到端耗时（ms）

|数据集|raw|SF04|BSZstd3-64K|
|---|---:|---:|---:|
|astro_mhd_f64|121.765|35.146|31.608|
|wave_f32|127.604|92.658|123.745|
|hdr_night_f32|110.137|65.576|67.694|
|nyc_taxi2015_f64|143.492|110.786|154.195|
|msg_bt_f64|51.756|59.471|58.584|
|db_food_f64|8.909|7.103|7.840|
|blind3_sci_copper_d2x_f32|69.701|59.827|77.496|
|合计（未舍入值求和）|633.365|430.567|521.162|
|有效 GB/s|4.740|6.972|5.760|
|文件字节合计|3001926056|880442375|1369767452|

逐集三路长度与参考全部相同，147 次全字节比较通过。SF04 汇总相对 raw 为 1.471×，相对 BS 为 1.210×；astro 上 BS 更快，msg_bt 上 raw 最快。

局限：这是单机、固定集顺序、按集复用新写文件的预热后测量，不是设备冷缓存。未清缓存；直接读取和刷新不能排除控制器缓存、文件布局、后台负载、热状态等影响。六种排列平衡读取位置，不平衡写入顺序；不同于原程序跨集轮转，不能把两次结果差异单独归因于顺序。重跑覆盖 CSV 和 JSON，不自动更新本页快照。
