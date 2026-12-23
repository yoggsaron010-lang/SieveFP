"""Run native M7 benchmarks from any working directory on Windows."""
import datetime
import json
import math
import msvcrt
import os
from pathlib import Path
import platform
from statistics import median
import subprocess
import time
import winreg

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
BUILD = ROOT / 'build/modern'
PCO = BUILD / 'release/modern-pco.exe'
CPP = BUILD / 'bench.exe'
FLAGS = ['-O3', '-std=c++17', '-march=native', '-fopenmp']
RUSTFLAGS = '-C target-cpu=native'
P, K, F, S, SPEED, RATIO = ('Pcodec_L8', 'Pcodec_L8_8K', 'SieveFP_flat',
                            'SieveFP_v311', 'FPcompress_speed', 'FPcompress_ratio')


def specs():
    rows = []
    for suite in ('fresh_ood_v311', 'fcbench22', 'external_ood', 'blind_v3'):
        path = HERE / 'fc22.tsv' if suite == 'fcbench22' else ROOT / 'data' / suite / 'specs.tsv'
        for line in path.read_text().splitlines():
            if not line.strip() or line.startswith('#'):
                continue
            name, group, dtype, rel, dims = line.split()
            if group == 'DB_SPARSE':
                continue
            dims = list(map(int, dims.replace('x', ',').split(',')))
            size = (ROOT / rel).stat().st_size
            if math.prod(dims) * {'f32': 4, 'f64': 8}[dtype] != size:
                raise ValueError(name)
            rows.append(dict(name=name, group=group, suite=suite, dtype=dtype,
                             path=rel, dims=dims, orig_bytes=size))
    if len(rows) != 48 or len({r['name'] for r in rows}) != 48:
        raise ValueError('expected 48 unique names')
    return rows


def output(*cmd):
    return subprocess.check_output(cmd, cwd=ROOT, text=True, timeout=180).strip()


def measure(row):
    fresh = row['suite'] == 'fresh_ood_v311'
    args = [row['path'], row['dtype'], '3' if fresh else '1']
    p, k = map(json.loads, output(PCO, *args).splitlines())
    blocks = (math.prod(row['dims']) + 8191) // 8192
    if k['index_bytes'] != 16 + (blocks + 1)*8:
        raise ValueError('offset size')
    k.update(n_tiles=blocks, payload_bytes=k['comp_bytes'] - k['index_bytes'])
    cells = list(map(json.loads, output(CPP, *args, *map(str, row['dims'])).splitlines()))
    methods = {P: p, K: k, F: cells[0], S: cells[1] if len(cells)>1 else cells[0]}
    if fresh:
        methods[SPEED], methods[RATIO] = cells[2:]
    for cell in methods.values():
        if not cell['bit_exact'] or cell['comp_bytes'] <= 0:
            raise ValueError(row['name'])
        for key, values in cell.items():
            if key.startswith(('enc_', 'dec_')) and (min(values)<=0 or len(values)!=int(args[2])):
                raise ValueError(key)
    row['methods'] = methods


def aggregate(rows):
    raw = sum(r['orig_bytes'] for r in rows)
    result = dict(n=len(rows), orig_bytes=raw, methods={})
    for method in rows[0]['methods']:
        cells = [r['methods'][method] for r in rows]
        size = sum(c['comp_bytes'] for c in cells)
        data = dict(comp_bytes=size, agg_cr=raw/size)
        for key in cells[0]:
            if key.startswith(('enc_', 'dec_')):
                data[key+'_GBps'] = raw / 1e9 / sum(median(c[key]) for c in cells)
        for sieve in (S, F):
            delta = [c['comp_bytes']-r['methods'][sieve]['comp_bytes'] for r,c in zip(rows,cells)]
            data[sieve] = dict(bytes_saved=sum(delta), agg_cr_gain=size/(size-sum(delta))-1,
                               wtl=[sum(x>0 for x in delta),delta.count(0),sum(x<0 for x in delta)])
        result['methods'][method] = data
    return result


def main():
    rows = specs()
    BUILD.mkdir(exist_ok=True, parents=True)
    with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r'HARDWARE\DESCRIPTION\System\CentralProcessor\0') as cpu:
        model = winreg.QueryValueEx(cpu, 'ProcessorNameString')[0].strip()
    meta = dict(cpu=model, logical_processors=os.cpu_count(), os=platform.platform(),
                python=platform.python_version(), rust=output('rustc','-vV'), cargo=output('cargo','-V'),
                cxx=output('g++','--version').split('\nInstalledDir:')[0], flags=FLAGS, rustflags=RUSTFLAGS, pco='1.1.0',
                threads=1, fresh_extra_threads=[16], ns44_trials=1, fresh_trials=3,
                timings='seconds; GBps = total raw decimal GB / sum of per-input median seconds')
    subprocess.run(['cargo','build','--release','--locked','--manifest-path',HERE/'Cargo.toml',
                    '--target-dir',BUILD],cwd=ROOT,check=True,env=dict(os.environ,RUSTFLAGS=RUSTFLAGS),timeout=180)
    subprocess.run(['g++',*FLAGS,HERE/'bench.cpp','-o',CPP],cwd=ROOT,check=True,timeout=120)
    with (BUILD.parent/'tpds_timing.lock').open('a+b') as lock:
        deadline = time.monotonic()+600
        while True:
            lock.seek(0)
            try:
                msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
                break
            except OSError:
                if time.monotonic()>deadline:
                    raise TimeoutError('timing lock')
                time.sleep(0.5)
        try:
            meta['start_utc'] = datetime.datetime.now(datetime.UTC).isoformat()
            for i,row in enumerate(rows,1):
                print(i, row['name'], flush=True)
                measure(row)
            meta['end_utc'] = datetime.datetime.now(datetime.UTC).isoformat()
        finally:
            lock.seek(0)
            msvcrt.locking(lock.fileno(), msvcrt.LK_UNLCK, 1)
    fresh, ns = rows[:4], rows[4:]
    groups = {'Fresh-OOD-4':aggregate(fresh),'NS-44':aggregate(ns),
              'FCBench-22':aggregate(ns[:22]),'External-22':aggregate(ns[22:])}
    loo = {r['name']:aggregate([x for x in fresh if x!=r]) for r in fresh}
    result = dict(meta=meta, groups=groups, fresh_leave_one_out=loo, datasets=rows)
    (HERE/'summary.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n',encoding='utf-8')
    print('Verified all 48 inputs.')


if __name__ == '__main__':
    main()
