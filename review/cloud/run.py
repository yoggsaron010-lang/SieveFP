"""One job per process; durable observations. No cloud API or network access."""
import argparse
from contextlib import contextmanager
import datetime as dt
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import random
import shutil
import subprocess
import sys
import time
from compile import ROOT, BIN, EXE, integrity, digest
from report import validate, summarize, save

TEAMS=(1,8,16,32,64,128)
METHODS=('v31','v311','fp_speed','fp_ratio','bs64','bs4m','z4m')
POLICIES=('static','dynamic,1','dynamic,4','dynamic,16','guided,1')
SEED=311064
ENV={'OMP_DYNAMIC':'FALSE','OMP_PLACES':'cores','OMP_PROC_BIND':'close','OMP_MAX_ACTIVE_LEVELS':'1',
     'OMP_WAIT_POLICY':'PASSIVE','LC_ALL':'C'}

def utc():return dt.datetime.now(dt.timezone.utc).isoformat()


def plan(ds,smoke):
    rng=random.Random(SEED)
    teams=(1,2) if smoke else TEAMS
    tasks=[]
    def put(stage,d,nt,mode,policy='',copies=1):
        exe='controls' if mode in METHODS[2:] else mode
        dims=list(d['dims']); dims[0]*=copies
        k='-'.join(str(x) for x in [stage,d['name'],nt,mode,policy.replace(',','_') or 'fixed',copies])
        tasks.append(dict(id=k,phase=stage,name=d['name'],path=d['path'],dtype=d['dtype'],dims=dims,
                          threads=nt,mode=mode,exe=exe,policy=policy,copies=copies,raw=d['bytes']*copies,
                          rounds=1 if smoke else 3,reference=d.get('sf_bytes') if copies==1 else None))
    for d in ds:
        batch=[(nt,m) for nt in teams for m in METHODS];rng.shuffle(batch)
        for nt,m in batch:put('main',d,nt,m)
    for d in ds:
        for nt in teams:put('profile',d,nt,'profile')
    for d in ds:
        batch=[(nt,p) for nt in ((2,) if smoke else (16,64,128)) for p in POLICIES]
        rng.shuffle(batch)
        for nt,p in batch:
            for mode in ('sched','loads'):put('policy',d,nt,mode,p)
    wave=next(d for d in ds if d['name']=='wave_f32')
    for copies in ((2,) if smoke else (2,8,16,32)):
        batch=[(nt,m) for nt in ((2,) if smoke else (16,64,128)) for m in ('v311','bs64')]
        rng.shuffle(batch)
        for nt,m in batch:put('stress',wave,nt,m,copies=copies)
    return tasks


def datasets(smoke,data,binpath):
    rows=json.loads((ROOT/'inputs.json').read_text())
    if not smoke:
        if digest(data)!=integrity()['data_sha256']:raise ValueError('array archive SHA-256')
        for d in rows:
            target=binpath/d['path']
            if not target.is_file() or digest(target)!=d['sha256']:
                raise ValueError('input missing or changed: '+d['name'])
        return rows
    # Truncated real inputs exercise 3D, column demux, ordinary 2D tails and f32 / f64 ports.
    samples=[]
    for name,dims in [('wave_f32',[32,128,256]),('nyc_taxi2015_f64',[65539,7]),
                      ('blind3_sci_copper_d2x_f32',[19,16385])]:
        src=next(d for d in rows if d['name']==name)
        n=math.prod(dims)*int(src['dtype'][1:])//8
        with open(binpath/src['path'],'rb') as f:prefix=f.read(n)
        if len(prefix)!=n:raise ValueError(name)
        (BIN/(name+'.sample')).write_bytes(prefix)
        samples.append(dict(name=name,dtype=src['dtype'],dims=dims,bytes=n,path='bin/'+name+'.sample',
                            sha256=hashlib.sha256(prefix).hexdigest()))
    return samples


def host():
    meta=dict(os=platform.system(),release=platform.release(),machine=platform.machine(),python=sys.version,
              environment=ENV,build=json.loads((BIN/'build.json').read_text()))
    if os.name!='nt':
        meta['cpus']=sorted(os.sched_getaffinity(0))
        meta['lscpu']=subprocess.check_output(['lscpu'],text=True,env=dict(os.environ,LC_ALL='C'))
        for f in ['cpu.max','memory.max','cpuset.cpus.effective']:
            p=Path('/sys/fs/cgroup')/f
            if p.is_file():meta[f]=p.read_text().strip()
        meta['boot_id']=digest('/proc/sys/kernel/random/boot_id')
        meta['available_kib']=int(next(l for l in Path('/proc/meminfo').read_text().splitlines()
                                      if l.startswith('MemAvailable:')).split()[1])
    for name,h in meta['build']['binary'].items():
        if digest(BIN/(name+EXE))!=h:raise ValueError('binary mismatch '+name)
    if meta['build']['manifest']!=digest(ROOT/'manifest.json'):raise ValueError('stale build')
    return meta


def guard(meta,smoke):
    if smoke:return
    if os.name=='nt' or len(meta['cpus'])<128:raise RuntimeError('full run needs 128 allowed Linux CPUs')
    count,period=meta.get('cpu.max','max 1').split()
    if count!='max' and int(count)<128*int(period):raise RuntimeError('cgroup CPU budget below 128')
    cap=meta.get('memory.max','max')
    if cap!='max' and int(cap)<96*2**30:raise RuntimeError('memory limit below 96 GiB')
    if meta['available_kib']<96*2**20:raise RuntimeError('less than 96 GiB available')
    if shutil.disk_usage(ROOT).free<2*2**30:raise RuntimeError('less than 2 GiB free')


@contextmanager
def timing_lock():
    p=Path(os.environ.get('SIEVE_LOCK',str(ROOT/'build/tpds_timing.lock')))
    p.parent.mkdir(exist_ok=True,parents=True)
    with p.open('a+b') as f:
        if os.name=='nt':
            import msvcrt
            for _ in range(120):
                f.seek(0)
                try:msvcrt.locking(f.fileno(),msvcrt.LK_NBLCK,1);break
                except OSError:time.sleep(0.25)
            else:raise TimeoutError('another local benchmark owns the lock')
        else:
            import fcntl
            fcntl.lockf(f,fcntl.LOCK_EX|fcntl.LOCK_NB,1,0)
        yield


def execute(root,j):
    cmd=[str(BIN/(j['exe']+EXE)),j['mode'],str(j['threads']),str(j['rounds']),str(root/j['path']),
         j['dtype'],str(j['copies']),*map(str,j['dims'])]
    env=dict(os.environ,**ENV,OMP_NUM_THREADS=str(j['threads']),OMP_SCHEDULE=j['policy'] or 'dynamic,4')
    t=time.monotonic();start=utc()
    proc=subprocess.run(cmd,env=env,text=True,capture_output=True,timeout=300)
    if proc.returncode:raise RuntimeError(f"{j['id']} exit {proc.returncode}: {proc.stderr[-2000:]}")
    result=dict(job=j,start=start,wall_s=time.monotonic()-t,stderr=proc.stderr,
                samples=[json.loads(row) for row in proc.stdout.splitlines()])
    validate(j,result)
    return result


def run(args):
    integrity();meta=host();guard(meta,args.smoke)
    data=ROOT.parent/'tpds_7datasets.tar.zst'
    folder=ROOT/('smoke' if args.smoke else 'out')
    folder.mkdir(exist_ok=True)
    source=Path(args.input_root).resolve() if args.input_root else ROOT
    if not args.smoke and source!=ROOT:raise ValueError('input override only valid for smoke test')
    rows=datasets(args.smoke,data,source)
    jobs=plan(rows,args.smoke)
    metadata=dict(smoke=args.smoke,seed=SEED,inputs=rows,host=meta,jobs=jobs)
    key=folder/'plan.json'
    if key.exists():
        recorded=json.loads(key.read_text())
        # Never mix hosts/builds. Ignore changing MHz and memory availability within the same boot.
        for item in (recorded,metadata):
            for k in ('lscpu','available_kib'):item['host'].pop(k,None)
        if metadata!=recorded:raise RuntimeError('plan, source, boot or executable changed; use a fresh kit')
    else:save(key,metadata)
    raw=folder/'raw';raw.mkdir(exist_ok=True)
    start=time.monotonic()
    for i,j in enumerate(jobs):
        path=raw/(j['id']+'.json')
        if path.exists():
            validate(j,json.loads(path.read_text()));continue
        print(utc(),f'{i+1}/{len(jobs)}',j['id'],flush=True)
        result=execute(ROOT,j);save(path,result)
        if args.stop_after and i+1>=args.stop_after:raise SystemExit(75)
    report=summarize(folder)
    save(folder/'summary.json',report)
    print('PASS',len(jobs),'jobs,',report['verified_roundtrips'],'exact outputs;',round(time.monotonic()-start,2),'s')


if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--smoke',action='store_true')
    ap.add_argument('--input-root')
    ap.add_argument('--stop-after',type=int)
    with timing_lock():run(ap.parse_args())
