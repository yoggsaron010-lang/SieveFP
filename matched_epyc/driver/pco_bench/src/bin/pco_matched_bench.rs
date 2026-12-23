// Persistent timing worker for indexed Pcodec L8 on the SF04 tile plan.
// Usage: pco_matched_bench <path> <dtype:f32|f64> <threads> <plan_file>
// Reads commands on stdin: warmup | run | quit. Emits one JSON object per line.
//
// The timed encode call includes: gathering each tile's words into tile order,
// writing one independent standalone level-8 Pcodec stream per tile, building
// the directory (two LE u64 counts + T+1 LE u64 absolute offsets, 24+8T bytes)
// and assembling the final frame. The timed decode call includes parsing the
// directory, decoding each stream and scattering words back to row-major order.
// Verification and the FNV-1a fingerprint are outside the timed intervals.

use pco::data_types::Number;
use pco::standalone::{simple_compress_into, simple_decompress_into};
use pco::ChunkConfig;
use std::cell::UnsafeCell;
use std::env;
use std::fs;
use std::io::{self, BufRead, Write};
use std::ops::Range;
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicUsize, Ordering};
use std::sync::Barrier;
use std::time::Instant;

const IDLE: u32 = 0;
const ENC: u32 = 1;
const DEC: u32 = 2;
const QUIT: u32 = 3;

#[derive(Clone, Copy)]
struct Tile {
    first: usize,
    width: usize,
    height: usize,
    depth: usize,
}

impl Tile {
    #[inline]
    fn elems(&self) -> usize {
        self.width * self.height * self.depth
    }
    fn rows(&self, row: usize, plane: usize) -> impl Iterator<Item = Range<usize>> + '_ {
        (0..self.depth).flat_map(move |z| {
            (0..self.height).map(move |y| {
                let start = self.first + z * plane + y * row;
                start..start + self.width
            })
        })
    }
}

/// Interior-mutable cell whose access is serialized by the worker barriers.
struct SyncCell<T>(UnsafeCell<T>);
unsafe impl<T> Sync for SyncCell<T> {}
impl<T> SyncCell<T> {
    fn new(v: T) -> Self {
        Self(UnsafeCell::new(v))
    }
    #[inline]
    fn get(&self) -> *mut T {
        self.0.get()
    }
}

trait Elem: Number + Default + Copy + Send + Sync {
    const BYTES: usize;
    fn bits_u64(self) -> u64;
    fn from_le(b: &[u8]) -> Self;
}

impl Elem for f32 {
    const BYTES: usize = 4;
    #[inline]
    fn bits_u64(self) -> u64 {
        u64::from(self.to_bits())
    }
    #[inline]
    fn from_le(b: &[u8]) -> Self {
        f32::from_le_bytes(b.try_into().unwrap())
    }
}

impl Elem for f64 {
    const BYTES: usize = 8;
    #[inline]
    fn bits_u64(self) -> u64 {
        self.to_bits()
    }
    #[inline]
    fn from_le(b: &[u8]) -> Self {
        f64::from_le_bytes(b.try_into().unwrap())
    }
}

struct Scratch<T> {
    gather: Vec<T>,
    decoded: Vec<T>,
    config: ChunkConfig,
}

impl<T: Elem> Scratch<T> {
    fn new() -> Self {
        Self {
            gather: Vec::with_capacity(8192),
            decoded: Vec::new(),
            config: ChunkConfig::default().with_compression_level(8),
        }
    }
}

fn fnv1a64(bytes: &[u8]) -> u64 {
    let mut h: u64 = 0xcbf29ce484222325;
    for &b in bytes {
        h ^= u64::from(b);
        h = h.wrapping_mul(0x100000001b3);
    }
    h
}

fn peak_rss() -> u64 {
    #[cfg(target_os = "linux")]
    {
        if let Ok(s) = fs::read_to_string("/proc/self/status") {
            for line in s.lines() {
                if let Some(rest) = line.strip_prefix("VmHWM:") {
                    if let Some(kb) = rest.split_whitespace().next() {
                        if let Ok(v) = kb.parse::<u64>() {
                            return v * 1024;
                        }
                    }
                }
            }
        }
        0
    }
    #[cfg(not(target_os = "linux"))]
    {
        0
    }
}

fn read_words<T: Elem>(path: &str) -> Vec<T> {
    let raw = fs::read(path).expect("read input");
    assert!(!raw.is_empty() && raw.len() % T::BYTES == 0, "invalid input size");
    raw.chunks_exact(T::BYTES).map(T::from_le).collect()
}

fn read_plan(path: &str) -> (usize, usize, Vec<Tile>) {
    let txt = fs::read_to_string(path).expect("read plan");
    let mut it = txt
        .split_whitespace()
        .map(|s| s.parse::<usize>().expect("plan integer"));
    let row = it.next().expect("plan row");
    let plane = it.next().expect("plan plane");
    let mut tiles = Vec::new();
    while let Some(first) = it.next() {
        let width = it.next().expect("tile width");
        let height = it.next().expect("tile height");
        let depth = it.next().expect("tile depth");
        tiles.push(Tile {
            first,
            width,
            height,
            depth,
        });
    }
    assert!(it.next().is_none(), "trailing plan tokens");
    (row, plane, tiles)
}

fn run<T: Elem>(path: String, nt: usize, plan_path: String) {
    let x = read_words::<T>(&path);
    let (row, plane, tiles) = read_plan(&plan_path);
    let n = x.len();
    let raw_bytes = n * T::BYTES;
    let tlen = tiles.len();
    assert!(tlen > 0, "empty tile plan");
    let mut covered: usize = 0;
    for t in &tiles {
        let m = t.elems();
        assert!(t.width > 0 && t.height > 0 && t.depth > 0 && m > 0, "bad tile");
        let last = t.first
            + (t.depth - 1) * plane
            + (t.height - 1) * row
            + t.width;
        assert!(last <= n, "tile out of bounds");
        covered = covered.checked_add(m).expect("coverage overflow");
    }
    assert_eq!(covered, n, "tiles do not partition the input");
    let hdr = 24 + 8 * tlen;

    let blobs: Vec<SyncCell<Vec<u8>>> = (0..tlen).map(|_| SyncCell::new(Vec::new())).collect();
    let out_cell = SyncCell::new(Vec::<u8>::new());
    let y_cell = SyncCell::new(vec![T::default(); n]);
    let offsets_cell = SyncCell::new(Vec::<u64>::new());

    let cmd = AtomicU32::new(IDLE);
    let next_tile = AtomicUsize::new(0);
    let failed = AtomicBool::new(false);
    let copied = AtomicUsize::new(0);
    let barrier = Barrier::new(nt + 1);

    println!(
        "{{\"ready\":true,\"method\":\"pco_matched\",\"threads\":{},\"raw\":{},\"tiles\":{}}}",
        nt, raw_bytes, tlen
    );
    io::stdout().flush().expect("flush ready");

    let y_addr = unsafe { (*y_cell.get()).as_mut_ptr() as usize };

    std::thread::scope(|scope| {
        let x_ref = &x;
        let tiles_ref = &tiles;
        let blobs_ref = &blobs;
        let out_ref = &out_cell;
        let offs_ref = &offsets_cell;
        let cmd_ref = &cmd;
        let next_ref = &next_tile;
        let failed_ref = &failed;
        let copied_ref = &copied;
        let barrier_ref = &barrier;

        for _ in 0..nt {
            scope.spawn(move || {
                let mut scratch = Scratch::<T>::new();
                loop {
                    barrier_ref.wait();
                    let c = cmd_ref.load(Ordering::Acquire);
                    if c == QUIT {
                        break;
                    }
                    if c == ENC {
                        loop {
                            let idx = next_ref.fetch_add(1, Ordering::Relaxed);
                            if idx >= tlen {
                                break;
                            }
                            let tile = tiles_ref[idx];
                            scratch.gather.clear();
                            for span in tile.rows(row, plane) {
                                scratch.gather.extend_from_slice(&x_ref[span]);
                            }
                            let dest = unsafe { &mut *blobs_ref[idx].get() };
                            dest.clear();
                            if simple_compress_into(&scratch.gather, &scratch.config, &mut *dest)
                                .is_err()
                            {
                                failed_ref.store(true, Ordering::Relaxed);
                                break;
                            }
                        }
                    } else if c == DEC {
                        let out = unsafe { &*out_ref.get() };
                        let offs = unsafe { &*offs_ref.get() };
                        let y_base = y_addr as *mut T;
                        loop {
                            let idx = next_ref.fetch_add(1, Ordering::Relaxed);
                            if idx >= tlen {
                                break;
                            }
                            let tile = tiles_ref[idx];
                            let m = tile.elems();
                            let a = offs[idx] as usize;
                            let b = offs[idx + 1] as usize;
                            if a > b || b > out.len() {
                                failed_ref.store(true, Ordering::Relaxed);
                                break;
                            }
                            scratch.decoded.clear();
                            scratch.decoded.resize(m, T::default());
                            match simple_decompress_into(&out[a..b], &mut scratch.decoded) {
                                Ok(p) if p.finished && p.n_processed == m => {}
                                _ => {
                                    failed_ref.store(true, Ordering::Relaxed);
                                    break;
                                }
                            }
                            let mut local = 0usize;
                            for (span, vals) in tile
                                .rows(row, plane)
                                .zip(scratch.decoded.chunks_exact(tile.width))
                            {
                                unsafe {
                                    std::ptr::copy_nonoverlapping(
                                        vals.as_ptr(),
                                        y_base.add(span.start),
                                        vals.len(),
                                    );
                                }
                                local += vals.len();
                            }
                            copied_ref.fetch_add(local, Ordering::Relaxed);
                        }
                    }
                    barrier_ref.wait();
                }
            });
        }

        // Main-thread helpers. Workers never touch `out` or `offsets` except
        // while a DEC job is running, and never touch `blobs` except in ENC.
        let stdin = io::stdin();
        for line in stdin.lock().lines() {
            let line = match line {
                Ok(l) => l,
                Err(_) => break,
            };
            let cmd_str = line.trim();
            if cmd_str.is_empty() {
                continue;
            }
            if cmd_str == "quit" {
                break;
            }
            let warmup = match cmd_str {
                "warmup" => true,
                "run" => false,
                other => {
                    eprintln!("unknown command: {}", other);
                    std::process::exit(2);
                }
            };

            // ---------- encode ----------
            next_tile.store(0, Ordering::Relaxed);
            failed.store(false, Ordering::Relaxed);
            cmd.store(ENC, Ordering::Release);
            let t_enc_start = Instant::now();
            barrier.wait();
            barrier.wait();
            // assemble directory + payload in tile order
            let out = unsafe { &mut *out_cell.get() };
            out.clear();
            out.resize(hdr, 0);
            let mut enc_ok = !failed.load(Ordering::Relaxed);
            let mut off_pos = 16usize;
            if enc_ok {
                for i in 0..tlen {
                    let blob = unsafe { &*blobs[i].get() };
                    if blob.is_empty() {
                        enc_ok = false;
                        break;
                    }
                    let off = out.len() as u64;
                    out[off_pos..off_pos + 8].copy_from_slice(&off.to_le_bytes());
                    off_pos += 8;
                    out.extend_from_slice(blob);
                }
            }
            let enc_ns = t_enc_start.elapsed().as_nanos() as i64;
            let mut comp_len: usize = 0;
            let mut enc_hash: u64 = 0;
            let mut enc_done = false;
            if enc_ok {
                let end = out.len() as u64;
                out[16 + 8 * tlen..24 + 8 * tlen].copy_from_slice(&end.to_le_bytes());
                out[0..8].copy_from_slice(&(n as u64).to_le_bytes());
                out[8..16].copy_from_slice(&(tlen as u64).to_le_bytes());
                comp_len = out.len();
                enc_hash = fnv1a64(out);
                enc_done = true;
            }

            // ---------- decode ----------
            let mut dec_ns: i64 = 0;
            let mut dec_ok = false;
            if enc_done {
                let out_ref = unsafe { &*out_cell.get() };
                let offs = unsafe { &mut *offsets_cell.get() };
                let t_dec_start = Instant::now();
                let mut parse_ok = out_ref.len() >= hdr;
                if parse_ok {
                    let n0 = u64::from_le_bytes(out_ref[0..8].try_into().unwrap()) as usize;
                    let t0 = u64::from_le_bytes(out_ref[8..16].try_into().unwrap()) as usize;
                    parse_ok = n0 == n && t0 == tlen;
                }
                if parse_ok {
                    offs.clear();
                    offs.resize(tlen + 1, 0);
                    for i in 0..=tlen {
                        let p = 16 + 8 * i;
                        let v = u64::from_le_bytes(out_ref[p..p + 8].try_into().unwrap());
                        offs[i] = v;
                    }
                    if offs[0] != hdr as u64 || offs[tlen] != out_ref.len() as u64 {
                        parse_ok = false;
                    }
                    if parse_ok {
                        for i in 0..tlen {
                            if offs[i] > offs[i + 1] {
                                parse_ok = false;
                                break;
                            }
                        }
                    }
                }
                if parse_ok {
                    // dispatch without including dispatch overhead separately:
                    next_tile.store(0, Ordering::Relaxed);
                    failed.store(false, Ordering::Relaxed);
                    copied.store(0, Ordering::Relaxed);
                    cmd.store(DEC, Ordering::Release);
                    barrier.wait();
                    barrier.wait();
                    dec_ns = t_dec_start.elapsed().as_nanos() as i64;
                    if !failed.load(Ordering::Relaxed)
                        && copied.load(Ordering::Relaxed) == n
                    {
                        let y = unsafe { &*y_cell.get() };
                        dec_ok = x
                            .iter()
                            .zip(y.iter())
                            .all(|(&a, &b)| a.bits_u64() == b.bits_u64());
                    }
                } else {
                    dec_ns = t_dec_start.elapsed().as_nanos() as i64;
                }
            }

            if !enc_done || !dec_ok {
                eprintln!(
                    "job failed: enc_ok={} dec_ok={} enc_ns={}",
                    enc_done, dec_ok, enc_ns
                );
                std::process::exit(1);
            }
            println!(
                "{{\"method\":\"pco_matched\",\"warmup\":{},\"raw\":{},\"compressed\":{},\"tiles\":{},\"fnv1a64\":\"{:016x}\",\"enc_ns\":{},\"dec_ns\":{},\"rss\":{},\"exact\":true}}",
                if warmup { "true" } else { "false" },
                raw_bytes,
                comp_len,
                tlen,
                enc_hash,
                enc_ns,
                dec_ns,
                peak_rss()
            );
            io::stdout().flush().expect("flush record");
        }

        // stop workers
        cmd.store(QUIT, Ordering::Release);
        barrier.wait();
    });
}

fn main() {
    let args: Vec<String> = env::args().collect();
    if args.len() != 5 {
        eprintln!("usage: pco_matched_bench <path> <dtype:f32|f64> <threads> <plan_file>");
        std::process::exit(2);
    }
    let path = args[1].clone();
    let dtype = args[2].as_str();
    let nt: usize = args[3].parse().expect("threads");
    let plan = args[4].clone();
    if nt == 0 {
        eprintln!("threads must be positive");
        std::process::exit(2);
    }
    match dtype {
        "f32" => run::<f32>(path, nt, plan),
        "f64" => run::<f64>(path, nt, plan),
        _ => {
            eprintln!("dtype must be f32 or f64");
            std::process::exit(2);
        }
    }
}
