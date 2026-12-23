from pathlib import Path
import winreg
import re, os, sys, subprocess as sp, time, msvcrt, platform, hashlib, json, datetime
from contextlib import contextmanager

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
BUILD = ROOT / 'build/backend'
SRC = ROOT / 'src/sievefp_v311'
LIB = ROOT / 'build/libzstd_asm_mt.a'
EXE = BUILD / 'backend.exe'
FLAGS = ['-std=c++17','-O3','-march=native','-fopenmp']


def instrument():
    src = (SRC/'sieve_codec.hpp').read_text(encoding='utf8')
    def replace(a,b):
        nonlocal src
        if src.count(a)!=1: raise ValueError(a)
        src=src.replace(a,b)
    for i,arg in enumerate(['ws.dict_codes','plane','ws.dict10_lo','ws.dict10_hi','hi_buf','ws.mask_bytes']):
        replace('rans_compress_u8('+arg+',',f'::dispatch({i},'+arg+',')
    assert 'rans_compress_u8(' not in src and src.count('rans_decompress_u8_safe(')==6
    src=src.replace('rans_decompress_u8_safe(', '::restore(')
    replace('std::vector<std::vector<uint8_t>> blobs(n_tiles);', '''std::vector<std::vector<uint8_t>> blobs(n_tiles);
    if (::capture) ::tape.resize(n_tiles);''')
    replace('size_t tlen = encode_tile_core<PT>', '''if (::capture) {
                ::tile_log = &::tape[t];
                ::tile_log->bp=t_stats.n_bplane_tried;
                ::tile_log->d10=t_stats.n_dict10_tried;
                ::tile_log->narrow=t_stats.n_f32_narrow_tried;
            }
            size_t tlen = encode_tile_core<PT>''')
    replace('blobs[t].assign(tbuf.data(), tbuf.data() + tlen);','''if (::capture) {
                ::tile_log->mode=tbuf[0];
                if(tbuf[0]==BLK_ENCODED) ::tile_log->flags=tbuf[1];
                ::tile_log->bp=t_stats.n_bplane_tried-::tile_log->bp;
                ::tile_log->d10=t_stats.n_dict10_tried-::tile_log->d10;
                ::tile_log->narrow=t_stats.n_f32_narrow_tried-::tile_log->narrow;
            }
            blobs[t].assign(tbuf.data(), tbuf.data() + tlen);''')
    for i in (0,2):
        a=f'p += ::dispatch({i},'
        replace(a,'if (::capture) ::tile_log->dictionary.insert(::tile_log->dictionary.end(),out,out+p);\n    '+a)
    for a,b in [('bp += encode_stage3<PT>', 'pred=best_pred'),('size_t s3_len = encode_stage3<float>', 'inner=inner_pred')]:
        replace(a, 'if (::capture) ::tile_log->'+b+';\n        '+a)
    (BUILD/'instrumented.hpp').write_text(src, encoding='utf8')


def datasets():
    source=(ROOT/'src/bench_v31_factorial.cpp').read_text(encoding='utf8')
    rows=re.findall(r'\{"([^"]+)",\s*"fcbench22",\s*"([^"]+)",\s*"(f\d+)",\s*"(data/[^" ]+)",\s*\{([0-9, ]+)\}',source)
    assert len(rows)==22
    for group in ('external_ood','blind_v3'):
        for line in (ROOT/'data'/group/'specs.tsv').read_text().splitlines():
            row=line.split('\t')
            if row[1]!='DB_SPARSE': rows.append(row)
    assert len(set(r[0] for r in rows))==len(rows)==44
    assert sum((ROOT/r[3]).stat().st_size for r in rows)==8644269860
    return rows


@contextmanager
def exclusive():
    with (ROOT/'build/tpds_timing.lock').open('a+b') as f:
        f.seek(0)
        for i in range(600):
            try:
                msvcrt.locking(f.fileno(),msvcrt.LK_NBLCK,1)
                break
            except OSError:
                time.sleep(1)
        else: raise TimeoutError('Timing lock busy')
        try: yield
        finally:
            f.seek(0)
            msvcrt.locking(f.fileno(),msvcrt.LK_UNLCK,1)


def main():
    BUILD.mkdir(parents=True,exist_ok=True)
    rows=datasets()
    with exclusive():
        instrument()
        sp.run(['clang++',*FLAGS,'-I',BUILD,'-I',SRC,'-I',ROOT/'baselines/zstd/lib', HERE/'bench.cpp',LIB,'-o',EXE],cwd=ROOT,check=True)
        with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE,r'HARDWARE\DESCRIPTION\System\CentralProcessor\0') as key:
            brand=winreg.QueryValueEx(key,'ProcessorNameString')[0].strip()
        env=dict(cpu=brand,platform=platform.platform(),processor=platform.processor(),logical_cpu=os.cpu_count(),python=sys.version,
                 compiler=sp.check_output(['clang++','--version'],text=True).splitlines()[0],flags=FLAGS,
                 started=datetime.datetime.now().astimezone().isoformat(),sha256={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in [LIB,*SRC.glob('*.hpp'),HERE/'bench.cpp',HERE/'run.py']})
        with (BUILD/'raw.txt').open('w',encoding='utf8') as fp:
            for i,(name,group,dtype,path,dims) in enumerate(rows):
                print(i+1,name,flush=True)
                print('dataset',name,group,dtype,path,dims.replace(' ',''),file=fp,flush=True)
                sp.run([EXE,str(i),name,dtype,path,*dims.split(',')],stdout=fp,cwd=ROOT,check=True,timeout=180)
        env['finished']=datetime.datetime.now().astimezone().isoformat()
        (BUILD/'environment.json').write_text(json.dumps(env,indent=2))
    sp.run([sys.executable,'-B',HERE/'summarize.py'],check=True)


if __name__=='__main__': main()
