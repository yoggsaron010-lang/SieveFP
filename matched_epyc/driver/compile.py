"""Build the matched-layout timing kit in an extracted directory.

No downloads, package installation or changes to frozen sources.
On Linux the expected toolchain is Clang/GCC with OpenMP, libzstd and
Cargo/Rust (offline build from the bundled vendor directory).
"""
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

ROOT = Path(__file__).resolve().parent
BIN = ROOT / 'bin'
EXE = '.exe' if os.name == 'nt' else ''


def digest(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for b in iter(lambda: f.read(2 ** 20), b''):
            h.update(b)
    return h.hexdigest()


def integrity():
    man = json.loads((ROOT / 'manifest.json').read_text(encoding='utf8'))
    for k, h in man['files'].items():
        p = ROOT / k
        if not p.is_file() or digest(p) != h:
            raise ValueError('modified input: ' + k)
    return man


def first_line(cmd):
    return subprocess.check_output(cmd, text=True).splitlines()[0]


def compiler_path():
    env = os.environ.get('CXX')
    if env:
        return env
    for name in ('clang++', 'g++'):
        p = shutil.which(name)
        if p:
            return p
    raise RuntimeError('no C++ compiler found; set CXX=clang++ or CXX=g++')


def build():
    man = integrity()
    BIN.mkdir(exist_ok=True)
    cxx = compiler_path()
    meta = {
        'compiler': first_line([cxx, '--version']),
        'cxx': cxx,
        'manifest': digest(ROOT / 'manifest.json'),
        'python': sys.version.split()[0],
        'os': os.name,
        'commands': {},
        'binary': {},
    }
    base = [cxx, '-O3', '-std=c++20', '-march=native', '-fopenmp',
            '-fno-strict-aliasing', '-I.', '-Isrc/sievefp_v311']

    # 1) SF04 tile plan exporter (PR #1 review/matched/plan.cpp, unchanged logic)
    cmd = [cxx, '-O3', '-std=c++20', '-march=native', '-I.', 'review/matched/plan.cpp',
           '-o', 'bin/plan' + EXE]
    print('Building plan', flush=True)
    subprocess.run(cmd, cwd=ROOT, check=True)
    meta['commands']['plan'] = cmd

    # 2) SieveFP v3.1.1 worker
    cmd = base + ['-DSF_HEADER="src/sievefp_v311/sieve_codec.hpp"', '-DMETHOD_NAME="sf04"',
                  'bench_worker.cpp', '-o', 'bin/sf04' + EXE]
    if os.name == 'nt':
        cmd.append('-lpsapi')
    print('Building sf04', flush=True)
    subprocess.run(cmd, cwd=ROOT, check=True)
    meta['commands']['sf04'] = cmd

    # 3) 64 KiB ByteSplit + Zstd-3 worker (original BS baseline)
    cmd = base + ['-DCONTROLS', '-DNDEBUG', '-DMETHOD_NAME="bs64"', 'bench_worker.cpp',
                  '-o', 'bin/bs64' + EXE]
    if os.name == 'nt':
        zi = os.environ.get('ZSTD_INCLUDE')
        zl = os.environ.get('ZSTD_LIB')
        if not zi or not zl:
            raise RuntimeError('on Windows set ZSTD_INCLUDE and ZSTD_LIB for local validation')
        cmd += ['-I' + zi, zl, '-lpsapi']
    else:
        cmd.append('-lzstd')
    print('Building bs64', flush=True)
    subprocess.run(cmd, cwd=ROOT, check=True)
    meta['commands']['bs64'] = cmd

    # 4) Rust indexed Pcodec L8 on the SF04 tile plan (vendored pco 1.1.0)
    cargo = os.environ.get('CARGO') or shutil.which('cargo')
    if not cargo:
        raise RuntimeError('cargo not found; this kit needs Cargo/Rust to build the Pcodec worker')
    rustc = os.environ.get('RUSTC') or shutil.which('rustc')
    env = dict(os.environ)
    env.setdefault('RUSTFLAGS', '-C target-cpu=native')
    cmd = [cargo, 'build', '--release', '--offline', '--locked',
           '--manifest-path', 'Cargo.toml', '--target-dir', '../build_pco']
    print('Building pco_matched_bench', flush=True)
    subprocess.run(cmd, cwd=ROOT / 'pco_bench', check=True, env=env)
    src = ROOT / 'build_pco' / 'release' / ('pco_matched_bench' + EXE)
    dst = BIN / ('pco_matched_bench' + EXE)
    shutil.copy2(src, dst)
    meta['commands']['pco_matched_bench'] = cmd
    meta['cargo'] = first_line([cargo, '--version'])
    meta['rustc'] = first_line([rustc, '--version']) if rustc else ''
    meta['rustflags'] = env['RUSTFLAGS']
    meta['pco_version'] = '1.1.0'

    for name in ('plan', 'sf04', 'bs64', 'pco_matched_bench'):
        meta['binary'][name] = digest(BIN / (name + EXE))
    meta['manifest'] = digest(ROOT / 'manifest.json')
    (BIN / 'build.json').write_text(json.dumps(meta, indent=2) + '\n', encoding='utf8')
    print('Built:', ', '.join(meta['binary']))


if __name__ == '__main__':
    build()
