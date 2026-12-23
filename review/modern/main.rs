use pco::{
    data_types::Number,
    standalone::{simple_compress_into, simple_decompress_into},
    ChunkConfig,
};
use std::{env, fs, time::Instant};
const K: usize = 8192;
fn put(dst: &mut [u8], i: usize, x: usize) {
    dst[i..i + 8].copy_from_slice(&(x as u64).to_le_bytes());
}
fn get(src: &[u8], i: usize) -> usize {
    u64::from_le_bytes(src[i..i + 8].try_into().unwrap()) as usize
}
trait Bits {
    fn bits(self) -> u64;
}
impl Bits for f32 {
    fn bits(self) -> u64 {
        self.to_bits() as u64
    }
}
impl Bits for f64 {
    fn bits(self) -> u64 {
        self.to_bits()
    }
}
fn bench<T: Number + Default + Bits>(x: &[T], indexed: bool, reps: usize) {
    let cfg = ChunkConfig::default().with_compression_level(8);
    let mut out = Vec::with_capacity(std::mem::size_of_val(x) + 1024 * 1024);
    let mut y = vec![T::default(); x.len()];
    let mut enc = vec![];
    let mut dec = vec![];
    let mut index = 0;
    for rep in 0..=reps {
        let n = if rep == 0 && reps == 1 {
            x.len().min(262144)
        } else {
            x.len()
        };
        let t = Instant::now();
        out.clear();
        if indexed {
            let count = n.div_ceil(K);
            index = 16 + 8 * (count + 1);
            out.resize(index, 0);
            put(&mut out, 0, n);
            put(&mut out, 8, count);
            for (i, chunk) in x[..n].chunks(K).enumerate() {
                let pos = out.len();
                put(&mut out, 16 + 8 * i, pos);
                simple_compress_into(chunk, &cfg, &mut out).unwrap();
            }
            let end = out.len();
            put(&mut out, 16 + 8 * count, end);
        } else {
            simple_compress_into(&x[..n], &cfg, &mut out).unwrap();
        }
        let a = t.elapsed().as_secs_f64();
        let d = Instant::now();
        let decode = |src: &[u8], dst: &mut [T]| {
            let p = simple_decompress_into(src, dst).unwrap();
            assert!(p.finished && p.n_processed == dst.len());
        };
        if indexed {
            assert_eq!(get(&out, 0), n);
            let count = get(&out, 8);
            assert_eq!(count, n.div_ceil(K));
            assert_eq!(get(&out, 16), index);
            assert_eq!(get(&out, 16 + 8 * count), out.len());
            for (i, dst) in y[..n].chunks_mut(K).enumerate() {
                decode(&out[get(&out, 16 + 8 * i)..get(&out, 24 + 8 * i)], dst);
            }
        } else {
            decode(&out, &mut y[..n]);
        }
        let b = d.elapsed().as_secs_f64();
        assert!(x[..n].iter().zip(&y).all(|(a, b)| a.bits() == b.bits()));
        if rep > 0 {
            enc.push(a);
            dec.push(b);
        }
    }
    println!(
        r#"{{"comp_bytes":{},"index_bytes":{},"bit_exact":true,"enc_1t":{:?},"dec_1t":{:?}}}"#,
        out.len(),
        index,
        enc,
        dec
    );
}
fn main() {
    let a: Vec<_> = env::args().collect();
    let buf = fs::read(&a[1]).unwrap();
    let reps = a[3].parse().unwrap();
    macro_rules! run {
        ($t:ty) => {{
            let x: Vec<_> = buf
                .chunks_exact(size_of::<$t>())
                .map(|b| <$t>::from_le_bytes(b.try_into().unwrap()))
                .collect();
            assert_eq!(x.len() * size_of::<$t>(), buf.len());
            drop(buf);
            for indexed in [false, true] {
                bench(&x, indexed, reps);
            }
        }};
    }
    match a[2].as_str() {
        "f32" => run!(f32),
        "f64" => run!(f64),
        _ => panic!(),
    }
}
