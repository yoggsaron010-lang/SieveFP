"""Windows author-side check. Repack, clean extraction, compile, interrupt/resume, negative checks."""
from pathlib import Path
import os
import subprocess
import sys
import json
import tempfile
import tarfile
import shutil
from pack import pack, ROOT, READY, sha


def run():
    package=pack()
    tmp=Path(tempfile.mkdtemp(dir=ROOT/'build',prefix='cloud_check_'))
    print('Verification directory:',tmp,flush=True)
    with tarfile.open(package) as z:z.extractall(tmp,filter='data')
    kit=tmp/'sievefp_cloud'
    env=dict(os.environ,CXX='clang++',ZSTD_INCLUDE=str(ROOT/'baselines/zstd/lib'),
             ZSTD_LIB=str(ROOT/'build/libzstd_asm.a'),SIEVE_LOCK=str(ROOT/'build/tpds_timing.lock'))
    def call(*args,expected=0):
        cmd=[sys.executable,'-B',*args]
        result=subprocess.run(cmd,cwd=kit,env=env,timeout=210)
        if result.returncode!=expected:raise RuntimeError('stage failed: '+repr(args))
    subprocess.run(['bash','-n','start.sh'],cwd=kit,check=True)
    call('-c',"from run import *; ds=json.loads((ROOT/'inputs.json').read_text()); jobs=plan(ds,False); "
         "assert len(jobs)==len({j['id'] for j in jobs})==570; "
         "assert sum(j['rounds']+1 for j in jobs)==2280; "
         "assert {j['raw'] for j in jobs if j['phase']=='stress'}=={2**30,4*2**30,8*2**30,16*2**30}")
    call('compile.py')
    smoke=['run.py','--smoke','--input-root',str(ROOT)]
    call(*smoke,'--stop-after','3',expected=75)
    pending=list((kit/'smoke/raw').glob('*.json'))
    assert len(pending)==3
    before={p:p.stat().st_mtime_ns for p in pending}
    call(*smoke)
    assert before=={p:p.stat().st_mtime_ns for p in pending}
    call('report.py','smoke')
    call('-c',"from report import *; p=next(Path('smoke/raw').glob('*.json')); d=json.loads(p.read_text()); "
         "d['samples'][1]['exact']=False;\ntry: validate(d['job'],d)\nexcept ValueError: pass\nelse: raise AssertionError('accepted bad output')")
    call('-c',"from report import *; p=next(Path('smoke/raw').glob('*.json')); f=p.rename(p.with_suffix('.removed')); "
         "\ntry: summarize(Path('smoke'))\nexcept ValueError: pass\nelse: raise AssertionError('accepted missing job')\nfinally: f.rename(p)")
    call('report.py','smoke')
    summary=json.loads((kit/'smoke/summary.json').read_text())
    report=dict(source=sha(package),smoke_jobs=summary['jobs'],full_plan_jobs=570,
                smoke_byte_comparisons=summary['verified_roundtrips'],resume='pass',
                missing_job_rejected=True,bad_output_rejected=True,server_timings=False,local=str(tmp))
    (READY/'local_check.json').write_text(json.dumps(report,indent=2))
    print('Local check PASS',report)

if __name__=='__main__':run()
