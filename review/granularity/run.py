"""Windows local independent-block sweep; invoke with python -B."""
import hashlib
import json
import math
import msvcrt
import os
import platform
import subprocess as sp
import sys
import time
import winreg
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from statistics import median, mean, pstdev

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
BUILD = ROOT / 'build/granularity'
SERVER = ROOT / 'src/bench_v31_linux_server.cpp'
LOG = ROOT / 'results/epyc9k65_128t/server_out/scaling_clang_native_close.json'
LIB = ROOT / 'build/libzstd_asm.a'
FLAGS = ['-std=c++17', '-O3', '-march=native', '-fopenmp', '-Ibaselines/zstd/lib']
CASES = ['db_rent_c99_f64', 'db_gov26_f64', 'blind3_sci_cesm_0_f32', 'sci_exaalt_xx_f32']
MT = min(6, os.cpu_count() or 1)  # smallest input has 7 blocks at 64 Ki elements


def digest(path):
    with path.open('rb') as file:
        return hashlib.file_digest(file, 'sha256').hexdigest()


@contextmanager
def exclusive():
    with (BUILD.parent / 'tpds_timing.lock').open('a+b') as file:
        deadline = time.monotonic() + 420
        while True:
            file.seek(0)
            try:
                msvcrt.locking(file.fileno(), msvcrt.LK_NBLCK, 1)
                break
            except OSError:
                if time.monotonic() >= deadline:
                    raise TimeoutError('Shared timing lock busy')
                time.sleep(1)
        try:
            yield
        finally:
            file.seek(0)
            msvcrt.locking(file.fileno(), msvcrt.LK_UNLCK, 1)


def compile_bench():
    # Keep throughput path untouched. Instrument a second copy for worker traces.
    src = SERVER.read_text(encoding='utf8')
    helpers = src[src.index('static inline void st_u32'):src.index('static void write_bin')]
    split = src[src.index('static inline void byte_split_f32'):src.index('static size_t bs_zstd_mt_compress')]
    codec = src[src.index('static size_t bs_zstd_mt_compress'):src.index('static void bs_zstd_range_query')]
    query = src[src.index('static void bs_zstd_range_query'):src.index('// 1.5 GiB STREAM')]
    probe = codec.replace('bs_zstd_mt_', 'profile_')
    end = '\n        }\n        ZSTD_free'
    assert probe.count(end) == 2
    probe = probe.replace(end, '''
            auto& worker = load[omp_get_thread_num()];
            worker.blocks++;
            worker.bytes += clen;
            worker.finish = us() - epoch;''' + end)
    probe = probe.replace('#pragma omp for', '        check(omp_get_num_threads()==threads);\n#pragma omp for')
    main = (HERE / 'bench.cpp').read_text(encoding='utf8')
    generated = BUILD / 'combined.cpp'
    generated.write_text(main.replace('// INSERT_SERVER_FUNCTIONS', helpers+split+codec+query+probe), encoding='utf8')
    exe = BUILD / 'sweep.exe'
    sp.run(['clang++', *FLAGS, generated, LIB, '-o', exe], cwd=ROOT, check=True, timeout=90)
    return exe


def profile(values, count, size):
    total, *workers = values
    blocks = list(map(int, workers[::3]))
    raw = list(map(int, workers[1::3]))
    finish = workers[2::3]
    assert len(blocks) == MT and sum(blocks) == count and sum(raw) == size
    assert max(finish) <= total
    return dict(blocks=blocks, raw_bytes=raw, last_block_us=finish, wall_us=total,
                idle_workers=blocks.count(0), block_cv=pstdev(blocks)/mean(blocks),
                tail_us=max(finish)-median(finish), post_last_us=total-max(finish))


def parse(output, size, ndims):
    cases = []
    for line in output.splitlines():
        kind, *args = line.split()
        if kind == 'zstd':
            version = args[0]
        elif kind == 'case':
            k, blocks = map(int, args)
            row = dict(Ki_elements=k, blocks=blocks, runs={}, enc_profile=[], dec_profile=[])
            cases.append(row)
            points, payloads = [], []
        elif kind == 'time':
            nt, n, enc, dec = args
            row['frame_bytes'] = int(n)
            row['CR'] = size/int(n)
            row['header_footer_index_tags_bytes'] = 16+4*ndims+12+8*(blocks+1)+blocks
            runs = row['runs'].setdefault(nt, dict(enc_us=[], dec_us=[]))
            for key, val in [('enc', enc), ('dec', dec)]:
                samples = runs[key+'_us']
                samples.append(float(val))
                runs[key+'_GBs'] = size/median(samples)/1000
        elif kind == 'load':
            key = 'enc_profile' if len(row['enc_profile']) == len(row['dec_profile']) else 'dec_profile'
            row[key].append(profile(list(map(float, args)), blocks, size))
        elif kind == 'point':
            points.append(float(args[0]))
            payloads.append(int(args[1]))
            if len(points) == 512:
                row['point'] = dict(n=len(points), mean_blob_bytes=mean(payloads), index_bytes=16,
                                    **{f'p{p}_us': sorted(points)[math.ceil(p*len(points)/100)-1]
                                       for p in (50,95,99)})
        else:
            raise ValueError(line)
    assert sorted(c['Ki_elements'] for c in cases) == [2,4,8,16,32,64]
    for c in cases:
        assert 'point' in c and set(c['runs']) == {'1',str(MT)}
        for stage in ('enc', 'dec'):
            assert all(len(t[stage+'_us']) == 3 for t in c['runs'].values())
            samples = c[stage+'_profile']
            assert len(samples) == 3
            c[stage+'_median_tail_us'] = median(s['tail_us'] for s in samples)
            c[stage+'_speedup'] = c['runs'][str(MT)][stage+'_GBs']/c['runs']['1'][stage+'_GBs']
    return version, sorted(cases,key=lambda c:c['Ki_elements'])


def archived():
    log = json.loads(LOG.read_text())
    result = dict(source=LOG.relative_to(ROOT).as_posix(), sha256=digest(LOG),
                  environment={k:log[k] for k in ['compiler','isa','omp_proc_bind','omp_places']}, methods={})
    for method in log['scaling'][0]['methods']:
        data = {}
        for ds in log['scaling']:
            curve = {}
            for r in ds['methods'][method]:
                curve[str(r['threads'])] = {s:ds['orig_bytes']/1e9/median(r[s+'_s']) for s in ('enc','dec')}
            data[ds['dataset']] = curve
        summary = {}
        for nt in curve:
            summary[nt] = {}
            for s in ('enc','dec'):
                for v in data.values():
                    v[nt][s+'_speedup'] = v[nt][s]/v['1'][s]
                gb = median(v[nt][s] for v in data.values())
                summary[nt][s] = dict(median_GBs=gb, ratio_of_medians=gb/median(v['1'][s] for v in data.values()),
                                      median_of_ratios=median(v[nt][s+'_speedup'] for v in data.values()))
        result['methods'][method] = dict(per_dataset_GBs=data, across_datasets=summary)
    return result


def main():
    BUILD.mkdir(parents=True,exist_ok=True)
    assert MT >= 2
    with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r'HARDWARE\DESCRIPTION\System\CentralProcessor\0') as key:
        cpu = winreg.QueryValueEx(key, 'ProcessorNameString')[0].strip()
    env = dict(os.environ, OMP_PROC_BIND='false', OMP_DYNAMIC='false', OMP_WAIT_POLICY='PASSIVE', KMP_BLOCKTIME='0')
    meta = dict(cpu=cpu, logical_cpus=os.cpu_count(), os=platform.platform(), python=sys.version,
                compiler=sp.check_output(['clang++','--version'], text=True).splitlines()[0], flags=FLAGS,
                threading={k:v for k,v in env.items() if k in ('OMP_PROC_BIND','OMP_DYNAMIC','OMP_WAIT_POLICY','KMP_BLOCKTIME')},
                threads=[1,MT], sha256={p.relative_to(ROOT).as_posix():digest(p) for p in (LIB,SERVER,HERE/'bench.cpp',HERE/'run.py')})
    specs = {}
    for subset in ('external_ood','blind_v3'):
        for line in (ROOT/'data'/subset/'specs.tsv').read_text().splitlines():
            name, group, dtype, rel, shape = line.split('\t')
            specs[name] = (group,dtype,rel,shape.split(','))
    result = dict(local_environment=meta, local_linear_BS_Zstd3={}, archived_epyc=archived())
    with exclusive():
        meta['start_utc'] = datetime.now(timezone.utc).isoformat()
        exe = compile_bench()
        for name in CASES:
            group,dtype,rel,dims = specs[name]
            width = {'f32':4,'f64':8}[dtype]
            size = (ROOT/rel).stat().st_size
            assert size == math.prod(map(int,dims))*width
            print(name, flush=True)
            output = sp.check_output([exe,rel,str(width),str(MT),*dims],cwd=ROOT,env=env,text=True,timeout=120)
            version,rows = parse(output,size,len(dims))
            meta['zstd'] = version
            result['local_linear_BS_Zstd3'][name] = dict(group=group,dtype=dtype,source=rel,sha256=digest(ROOT/rel),
                                                       raw_bytes=size,order=[int(l.split()[1]) for l in output.splitlines() if l.startswith('case ')],rows=rows)
        meta['end_utc'] = datetime.now(timezone.utc).isoformat()
    (HERE/'summary.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n', encoding='utf8')


if __name__ == '__main__':
    main()
