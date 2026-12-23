"""Fresh-four CPU scaling; times are local, not EPYC measurements."""
from pathlib import Path
import json
import os
import platform
import random
from statistics import median
import subprocess
import sys

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
BUILD=ROOT/'build/review_threads'
METHODS=('SieveFP_v311','FPcompress_speed','FPcompress_ratio')
TEAMS=(1,2,4,8,16)


def summarize(runs):
    result={}
    for name in METHODS:
        result[name]={}
        for nt in TEAMS:
            group=[r for r in runs if r['method']==name and r['threads']==nt]
            if len({r['name'] for r in group})!=4 or len(group)!=4:
                raise ValueError('Missing observation')
            raw=sum(z['raw'] for z in group)
            result[name][str(nt)]={k:raw/1e9/sum(median(z[k][1:]) for z in group) for k in ('enc','dec')}
    return result


def main():
    # Do not load any binaries or third-party packages for offline summarization.
    if '--check' in sys.argv:
        recorded=json.loads((HERE/'summary.json').read_text(encoding='utf-8'))
        if summarize(recorded['runs'])!=recorded['batch_GBps']:
            raise ValueError('Throughput mismatch')
        print('Checked 60 timed groups')
        return
    import msvcrt
    import time
    BUILD.mkdir(exist_ok=True,parents=True)
    inputs=json.loads((HERE.parent/'modern/summary.json').read_text(encoding='utf-8'))['datasets']
    fresh=[r for r in inputs if r['suite']=='fresh_ood_v311']
    assert len(fresh)==4
    cmd=['g++','-O3','-march=native','-std=c++17','-fopenmp','review/threads/bench.cpp',
         '-o','build/review_threads/bench.exe']
    env=dict(os.environ,OMP_DYNAMIC='FALSE')
    out=dict(platform=platform.platform(),cpu=platform.processor(),command=cmd,seed=3131,
             compiler=subprocess.check_output(['g++','--version'],text=True).splitlines()[0],runs=[])
    rng=random.Random(out['seed'])
    with (BUILD.parent/'tpds_timing.lock').open('a+b') as lock:
        for _ in range(180):
            lock.seek(0)
            try:
                msvcrt.locking(lock.fileno(),msvcrt.LK_NBLCK,1)
                break
            except OSError:
                time.sleep(.5)
        else:
            raise TimeoutError('Timing lock busy')
        try:
            subprocess.run(cmd,cwd=ROOT,check=True,timeout=90)
            for d in fresh:
                order=[(nt,m) for nt in TEAMS for m in range(3)]
                rng.shuffle(order)
                for nt,m in order:
                    method=METHODS[m]
                    args=[BUILD/'bench.exe',d['path'],d['dtype'],str(nt),str(m),*map(str,d['dims'])]
                    lines=subprocess.check_output(args,env=env,cwd=ROOT,text=True,timeout=120).splitlines()
                    if len(lines)!=4: raise ValueError(lines)
                    sizes,enc,dec=zip(*(line.split() for line in lines))
                    size=d['methods'][method]['comp_bytes']
                    if any(int(n)!=size for n in sizes): raise ValueError((method,d['name'],sizes,size))
                    out['runs'].append(dict(name=d['name'],method=method,threads=nt,raw=d['orig_bytes'],
                                            bytes=size,enc=list(map(float,enc)),dec=list(map(float,dec)),exact=True))
                print(d['name'],'verified',flush=True)
        finally:
            lock.seek(0)
            msvcrt.locking(lock.fileno(),msvcrt.LK_UNLCK,1)
    out['batch_GBps']=summarize(out['runs'])
    (HERE/'summary.json').write_text(json.dumps(out,indent=2,allow_nan=False)+'\n',encoding='utf-8')
    print(out['batch_GBps'])


if __name__=='__main__':
    main()
