# SieveFP server supplement — independent session

Ubuntu 24.04 x86-64, 128 schedulable CPUs, 256 GiB RAM recommended, at least 96 GiB available and 10 GiB free disk before transfer. Require Python 3.10+, Clang 18 with libomp-dev and C++20 standard headers, libzstd-dev, zstd, tar, coreutils and util-linux. No package installer, network calls or instance control are embedded. Only use approved private compute with permission to process these arrays. Run as an unprivileged user.

## Launch

Transfer the two archives and SHA256SUMS to a new private directory. Verify the digests against the author's copy before extraction. Never overlay a prior session. From that directory:

~~~sh
sha256sum -c SHA256SUMS
tar -xzf sievefp_cloud.tar.gz
cd sievefp_cloud
bash start.sh prepare
# Only after checking the smoke results, topology and CPU/memory limits:
bash start.sh run
~~~

To resume on the same host and boot, run the same final command. Do not recompile or move inputs between attempts. Every process has a 300 s timeout; a nonzero exit is a failed run, not an excluded sample. Check the last job ID, environment and logged stderr before deciding whether to resume. Run from a persistent shell or with redirected output. The last command builds ../sievefp_results.tar.gz with a checksum, not the arrays. Check its SHA-256 after retrieval, unpack it to a clean folder and run **python3 -B report.py out** there. This is an offline consistency check, not a substitute for independent log review. Do not release or delete the instance automatically.

## Measurement contract

- The seven historic inputs (3,001,926,056 bytes) are verified by hash and shape. Unmodified v3.1 and v3.1.1, the existing CPU port of FPcompress speed and ratio, ByteSplit + Zstd-3 (64 KiB, 4 MiB), and raw Zstd-3 (4 MiB) run at 1/8/16/32/64/128 requested threads. The last three are independent indexed frames with OpenMP chunk workers, not Zstd's internal worker pool. 4 MiB configurations cap the team by chunk count. FPcompress is the project's CPU port (including DP ratio's bucket sort), not an upstream GPU build. Do not claim identical indexing semantics.
- Use one compiler and flags for all targets. A separate process per case reads and materializes input before timing. The seed in plan.json shuffles methods and thread counts within each dataset. One warm-up and three measured encode/decode pairs reuse buffers. The timed APIs include workspaces, FP preprocessing, framing and output construction; verification, input reads, worker-count probe and XXH64 are outside timing. All rounds are byte-compared to input. Require consistent frame lengths and fingerprints across thread counts and SF04 builds. The SF04 length is checked against the prior server log. XXH64 is a diagnostic, not a proof of bitstream identity.
- Profile uses a temporary v3.1.1 header, frozen scheduling. The work-sharing experiment compares static, dynamic chunks 1/4/16 and guided minimum 1 at 16/64/128 threads. Only tile loops switch to schedule(runtime); final copying is unchanged. The original encoder and ordinary decoder use dynamic,4, but the column-demultiplexed decoder schedules row blocks with dynamic,1. Compare runtime variants against each other. Plain sched is timed; loads is separately instrumented. Report trace/plain overhead per side. Do not quote instrumented rates as production rates.
- Lane tuples: [tile count, input-equivalent bytes, summed tile ns, gather or scatter ns, last finish ns since API entry]. These are elapsed intervals, not CPU cycles. Work CV includes idle lanes; finish gap = max minus median over nonempty lanes. Encoded blobs are assigned inside the tile interval. Plan, prefix, team and final pack intervals are wall times. The team interval includes setup, barriers and stats merging; pack includes output resizing. Single-thread direct encoding has no parallel prefix, pack or team region. Frozen sieve, prediction, split, entropy and decode timer buckets are partial implementation counters, not exhaustive or necessarily disjoint; never divide summed worker time by frame wall time to infer serial fractions.
- Stress repeats the 512×512×512 wave_f32 array along the first axis, 2/8/16/32 copies (1/4/8/16 GiB), v3.1.1 vs BS64 at 16/64/128. This is a capacity test, not independent evidence of compression generalization. Peak RSS is the entire process, including input and buffers; memory placement follows serial initialization. Batch GB/s divides total input bytes by the sum of per-input median times in ns. Median GB/s takes the median of per-input rates. No device cache flush or system tuning.
- Full matrix: 294 main, 42 profile, 210 policy, 24 stress = 570 jobs, 2,280 exact output comparisons including warmups. The smoke test only uses reshaped real prefixes at 1 and 2 threads and one measured round. It has its own directory and is never aggregated with formal observations. Host details and build hashes are recorded in the plan. Keep the two archives, manifest and full results for reproduction.
