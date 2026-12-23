from pathlib import Path
import contextlib, hashlib, json, msvcrt, os, platform, subprocess, time
from datetime import datetime, timezone
import argparse
import shutil

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
BUILD = ROOT / 'build/review_access'
CODEC = ROOT / 'src/sievefp_v311/sieve_codec.hpp'
FLAGS = ['-std=c++17', '-O3', '-march=native', '-DNDEBUG', '-Isrc/sievefp_v311',
         '-Ibaselines/zstd/lib', '-Ibuild/review_access']


def instrument():
    source = CODEC.read_text(encoding='utf8')
    def patch(old, new):
        nonlocal source
        if source.count(old) != 1:
            raise ValueError('v311 source mismatch: '+old)
        source = source.replace(old, new)
    signature = source.index('inline DecodeStatus read_range_from_index(')
    end = source.index('RangeStats* stats_out) noexcept {', signature)
    source = source[:end] + source[end:].replace('RangeStats* stats_out)', 'RangeStats* stats_out, bool bbox=false)', 1)
    call = 'size_t n_iv = minimal_tx_intervals_2d(y0, th, nx, tw_step, nx_tiles, start_elem, end_elem, iv_lo, iv_hi);'
    patch(call, '''size_t n_iv;
                if (bbox && y_start != y_end) {
                    n_iv=1; iv_lo[0]=0; iv_hi[0]=nx_tiles-1;
                } else n_iv = ''' + call.split(' = ')[1])
    # With multiple planes BBox uses the existing full-slab loop, even at slab edges.
    patch('if (rz0 == rz1) {', 'if (rz0 == rz1 && (!bbox || z_start == z_end)) {')
    patch('else if (rz0 == z_start && rz1 == z_end && z_end == z_start + 1)',
          'else if (!bbox && rz0 == z_start && rz1 == z_end && z_end == z_start + 1)')
    call = 'size_t n_iv = minimal_tx_intervals_2d(y0, th, nx, 16, nx_tiles, loc_s, loc_e, iv_lo, iv_hi);'
    patch(call, '''size_t n_iv;
                    if (bbox && loc_s/nx != (loc_e-1)/nx) {
                        n_iv=1; iv_lo[0]=0; iv_hi[0]=nx_tiles-1;
                    } else n_iv = ''' + call.split(' = ')[1])
    (BUILD/'access_codec.hpp').write_text(source, encoding='utf8')


@contextlib.contextmanager
def exclusive():
    with (ROOT/'build/tpds_timing.lock').open('a+b') as lock:
        deadline = time.monotonic()+420
        while True:
            lock.seek(0)
            try:
                msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
                break
            except OSError as e:
                if time.monotonic() >= deadline:
                    raise TimeoutError('timing lock busy') from e
                time.sleep(.5)
        try:
            yield
        finally:
            lock.seek(0)
            msvcrt.locking(lock.fileno(), msvcrt.LK_UNLCK, 1)


def main():
    BUILD.mkdir(exist_ok=True, parents=True)
    parser = argparse.ArgumentParser()
    parser.add_argument('--resummarize-zstd', help='Reuse completed local CSV; specify Zstd version printed during that run')
    version = parser.parse_args().resummarize_zstd
    exe = BUILD/'access.exe'
    csv = BUILD/'samples.csv'
    if version:
        start = None
        stop = datetime.fromtimestamp(csv.stat().st_mtime, timezone.utc).isoformat()
    else:
        with exclusive():
            instrument()
            subprocess.run(['clang++', *FLAGS, HERE/'access.cpp', 'build/libzstd_asm_mt.a', '-o', exe],
                           cwd=ROOT, check=True, timeout=90)
            start = datetime.now(timezone.utc).isoformat()
            with csv.open('wb') as out:
                proc = subprocess.run([exe], cwd=ROOT, check=True, stdout=out, stderr=subprocess.PIPE, timeout=500)
            stop = datetime.now(timezone.utc).isoformat()
            version = proc.stderr.decode().splitlines()[0]
    from summarize import summarize
    result = summarize(csv)
    result['environment'] = dict(start_utc=start, stop_utc=stop, platform=platform.platform(),
        cpu=platform.processor(), logical_cpus=os.cpu_count(), python=platform.python_version(),
        compiler=subprocess.check_output(['clang++','--version'], text=True).splitlines()[0],
        flags=FLAGS, zstd=version, time_source='run' if start else 'CSV modification time', library='build/libzstd_asm_mt.a', threads=1,
        codec_sha256=hashlib.sha256(CODEC.read_bytes()).hexdigest())
    shutil.copyfile(csv, HERE/'samples.csv')
    (HERE/'summary.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n',encoding='utf8')
    print('Verified:', HERE/'summary.json')


if __name__ == '__main__':
    main()
