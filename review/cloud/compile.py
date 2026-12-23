"""Build in an extracted kit. No downloads, installation or changes to frozen code."""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
from variants import prepare

ROOT=Path(__file__).resolve().parent
BIN=ROOT/'bin'
EXE='.exe' if os.name=='nt' else ''
TARGETS={'v31':'src/sievefp_v31/sieve_codec.hpp','v311':'src/sievefp_v311/sieve_codec.hpp',
         'sched':'bin/sched.hpp','profile':'bin/profile.hpp','loads':'bin/loads.hpp','controls':None}


def digest(p):
    with open(p,'rb') as f:
        h=hashlib.sha256()
        for b in iter(lambda:f.read(2**20),b''):h.update(b)
        return h.hexdigest()


def integrity():
    man=json.loads((ROOT/'manifest.json').read_text())
    for k,h in man['files'].items():
        if digest(ROOT/k)!=h:raise ValueError('modified input: '+k)
    return man


def build():
    integrity(); BIN.mkdir(exist_ok=True);prepare(ROOT)
    compiler=os.environ.get('CXX','clang++')
    meta={'compiler':subprocess.check_output([compiler,'--version'],text=True).splitlines()[0],
          'manifest':digest(ROOT/'manifest.json'),'commands':{},'binary':{}}
    for name,path in TARGETS.items():
        cmd=[compiler,'-O3','-std=c++20','-march=native','-fopenmp','-fno-strict-aliasing',
             '-I.','-Isrc/sievefp_v311','bench.cpp','-o','bin/'+name+EXE]
        if path:
            cmd.append('-DSF_HEADER="'+path+'"')
            if name in ('profile','loads'):cmd.append('-DTRACE')
        else:
            cmd.extend(['-DCONTROLS','-DNDEBUG'])
            if os.name=='nt':cmd.extend(['-I'+os.environ['ZSTD_INCLUDE'],os.environ['ZSTD_LIB']])
            else:cmd.append('-lzstd')
        if os.name=='nt':cmd.append('-lpsapi')
        print('Building',name,flush=True)
        subprocess.run(cmd,cwd=ROOT,check=True)
        meta['commands'][name]=cmd
        meta['binary'][name]=digest(BIN/(name+EXE))
    for variant in ('profile','loads','sched'):
        meta.setdefault('derived',{})[variant]=digest(BIN/(variant+'.hpp'))
    (BIN/'build.json').write_text(json.dumps(meta,indent=2))


if __name__=='__main__':build()
