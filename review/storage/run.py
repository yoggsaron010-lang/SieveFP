import csv, io, itertools, json, msvcrt, os, platform, random, subprocess, time
from contextlib import contextmanager
from pathlib import Path
from statistics import median
from tempfile import TemporaryDirectory

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
BUILD = Path('build/review_storage')
SEED = 20260712
NAMES = ['raw', 'SF04', 'BSZstd3-64K']
FIELDS = ['dataset','round','position','path','bytes','read_ns','decode_ns','total_ns','exact']

@contextmanager
def exclusive():
    with open('build/tpds_timing.lock', 'a+b') as f:
        deadline = time.monotonic()+240
        f.seek(0)
        while True:
            try:
                msvcrt.locking(f.fileno(), msvcrt.LK_NBLCK, 1)
                break
            except OSError:
                if time.monotonic() >= deadline:
                    raise TimeoutError('timing lock busy')
                time.sleep(.5)
        try:
            yield
        finally:
            f.seek(0)
            msvcrt.locking(f.fileno(), msvcrt.LK_UNLCK, 1)


def main():
    os.chdir(ROOT)
    BUILD.mkdir(exist_ok=True)
    env = dict(os.environ, TMP=str(BUILD.resolve()), TEMP=str(BUILD.resolve()),
               OMP_DYNAMIC='FALSE', OMP_NUM_THREADS='16', OMP_THREAD_LIMIT='16')
    source = Path('src/bench_tpds_e2e_storage_io.cpp').read_text(encoding='utf8')
    prefix = source[:source.index('int main()')]
    specs = source[source.index('    const int NT ='):source.index('    // Step 1:')]
    if 'const int NT = 16;' not in specs:
        raise ValueError('unexpected source')
    ref = json.loads(Path('results/v311_e2e_storage_io.json').read_text())['datasets']
    if len(ref)!=7 or len({r['name'] for r in ref})!=7:
        raise ValueError('reference datasets')
    rng = random.Random(SEED)
    orders = [''.join(x) for x in itertools.permutations('012')]
    exe = BUILD/'storage.exe'
    cmd = ['g++','-std=c++17','-O3','-march=native','-fopenmp','-Isrc','-Ibaselines/zstd/lib',
           '-Ibuild/review_storage','review/storage/driver.cpp','build/libzstd_asm_mt.a','-o',str(exe)]
    rows = []
    with exclusive():
        (BUILD/'original.inc').write_text(prefix+specs, encoding='utf8')
        subprocess.run(cmd,check=True,env=env)
        for i, d in enumerate(ref):
            rng.shuffle(orders)
            with TemporaryDirectory(dir=BUILD) as tmp:
                result = subprocess.check_output([exe,str(i),os.path.relpath(tmp),*orders],env=env,text=True)
            data = list(csv.DictReader(io.StringIO(result),fieldnames=FIELDS))
            if len(data)!=21:
                raise ValueError(result)
            for j, row in enumerate(data):
                r, pos = divmod(j,3)
                k = int((['012']+orders)[r][pos])
                if (row['dataset']!=d['name'] or row['exact']!='1' or
                    [int(row[x]) for x in FIELDS[1:4]] != [r,pos+1,k] or
                    int(row['read_ns'])+int(row['decode_ns'])!=int(row['total_ns']) or
                    int(row['read_ns'])<=0 or (int(row['decode_ns'])>0)!=(k!=0)):
                    raise ValueError(row)
                row['path'] = NAMES[k]
                rows.append(row)
            print(d['name'], *orders, flush=True)
    with (HERE/'raw.csv').open('w',newline='') as f:
        w = csv.DictWriter(f,fieldnames=FIELDS)
        w.writeheader(); w.writerows(rows)
    report = dict(platform=platform.platform(), compiler=subprocess.check_output(['g++','--version'],text=True).splitlines()[0],
                  command=cmd,seed=SEED,threads=16,datasets={},aggregate={})
    for d in ref:
        paths = report['datasets'][d['name']] = {}
        for name, field in zip(NAMES,['raw_bytes','sf04_bytes','bsz3_64k_bytes']):
            group = [x for x in rows if x['dataset']==d['name'] and x['path']==name and x['round']!='0']
            size, = {int(x['bytes']) for x in group}
            paths[name] = dict(bytes=size,reference_bytes=d[field],delta_bytes=size-d[field],
                               **{k:median(int(x[k]) for x in group) for k in FIELDS[5:8]})
    for name in NAMES:
        report['aggregate'][name] = {key:sum(ds[name][key] for ds in report['datasets'].values())
                                     for key in paths[name]}
    for label, ds in [*report['datasets'].items(),('ALL',report['aggregate'])]:
        for stats in ds.values():
            stats['GB_s'] = ds['raw']['bytes']/stats['total_ns']
        ds['raw_over_SF04'] = ds['raw']['total_ns']/ds['SF04']['total_ns']
        ds['BS_over_SF04'] = ds[NAMES[2]]['total_ns']/ds['SF04']['total_ns']
        print(label, *(round(ds[n]['total_ns']/1e6,3) for n in NAMES))
    (HERE/'summary.json').write_text(json.dumps(report,indent=2)+'\n')
    if any(ds[n]['delta_bytes'] for ds in report['datasets'].values() for n in NAMES):
        raise ValueError('length mismatch; see summary.json')

if __name__ == '__main__':
    main()
