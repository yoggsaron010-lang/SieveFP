"""Single-rule SF04 replay, adapted from the review's reproduce.py."""
from pathlib import Path
from tempfile import TemporaryDirectory
import hashlib
import json
import platform
import subprocess
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
SRC = ROOT / 'src'
ARMS = ['default', 'narrow_probe', 'dict10_cardinality', 'dict10_sample_entropy',
        'dict10_full_entropy', 'bplane_bypass', 'bplane_sample_entropy',
        'dict10_margin', 'bplane_margin']


def preflight():
    pins = {
        'src/bench_tpds_gate_ablation_copper.cpp': '2282711ca8d8923e61c22be3cf926bc96b41ded0583632e23cf80b581e100538',
        'src/bench_v31_factorial.cpp': '1945b3323614d60324f539a2b5afdecc2ee1e64f04c0991947db9e479da3990b',
        'data/external_ood/specs.tsv': '6dd2feecde2e44a99f2da5b5d626c104ced079cb75b175b51e41aadd6c13dad9',
        'data/blind_v3/specs.tsv': '4f625c8708c489de8abda2e66790ec38e2ec5d9a3940cf8a1209767a56cc8075',
        'data/fresh_ood_v311/specs.tsv': '54569bf11ce26af9806aabc18777528760c5aa98c6c0edc62971f6f7f999a0ce',
    }
    for version in ('31', '311'):
        manifest = ROOT / f'FROZEN_V{version}_MANIFEST.json'
        files = json.loads(manifest.read_text(encoding='utf8'))['files']
        for stem in ('codec', 'rans', 'bitpack'):
            path = f'src/sievefp_v{version}/sieve_{stem}.hpp'
            pins[path] = files[path]['sha256']
    for path, digest in pins.items():
        if hashlib.sha256((ROOT / path).read_bytes()).hexdigest() != digest:
            raise RuntimeError('Revision mismatch: ' + path)
    return pins


def replace_one(s, key, value):
    if s.count(key) != 1:
        raise ValueError(f'Check source revision: expected one {key!r}')
    return s.replace(key, value)


def build_run(tmp, name, source, headers):
    cpp = tmp / f'{name}.cpp'
    cpp.write_text(source, encoding='utf-8')
    exe = tmp / (name + ('.exe' if sys.platform == 'win32' else ''))
    subprocess.run(['g++', '-std=c++20', '-O3', '-march=native', '-fopenmp',
                    '-I', str(headers), str(cpp), '-o', str(exe)], check=True, cwd=ROOT)
    return subprocess.check_output([str(exe)], cwd=ROOT, text=True)


def cardinality_copy(headers, switch):
    header = (headers / 'sieve_codec.hpp').read_text(encoding='utf-8')
    header = replace_one(header, 'uint16_t probe_freqs[232];', 'uint16_t probe_freqs[256];')
    return replace_one(header, 'if (probe_u >= 232) return false;', switch)


def witness(tmp):
    headers = SRC / 'sievefp_v31'
    original = (SRC / 'bench_v31_factorial.cpp').read_text(encoding='utf-8')
    fn = original.index('static size_t encode_tile_oracle_sf04(')
    start = original.rindex('template <typename PT>', 0, fn)
    end = original.index('\n}', fn) + 2
    wider = cardinality_copy(headers, '// No sample cardinality cutoff.')
    wider = replace_one(wider, 'namespace sievefp_v31 {',
                        'namespace wide { using namespace sievefp_v31;')
    (tmp / 'wide.hpp').write_text(wider, encoding='utf-8')
    source = '''#include <sieve_codec.hpp>
#include "wide.hpp"
#include <iostream>
#include <fstream>
namespace sf {using namespace sievefp_v31;using namespace sievefp_v31::detail;}
''' + original[start:end] + r'''
int main() {
  sf::ScopedCanonicalFPEnv fp;
  const uint32_t dims[3]={130,514,1026}; size_t n=130*514*1026;
  std::vector<uint64_t> raw(n); std::ifstream in("data/external_blind/astro_mhd_f64",std::ios::binary);
  if(!in.read((char*)raw.data(),n*8))return 2;
  bool swap=sf::detect_big_endian<double>(raw.data(),n);
  std::vector<sf::TileDesc> plan; sf::build_tile_plan(3,dims,n,false,plan);
  std::vector<uint8_t> cand(262144), best(73728);
  auto ws=std::make_unique<sf::CodecWorkspace<double>>();
  for(int t: {63,6410,6411}){auto td=plan[t];sf::copy_tile_in<uint64_t>(raw.data(),3,dims,false,td,ws->tile);
    size_t len=encode_tile_oracle_sf04<double>(td.m,td.th,td.tw,td.td,3,swap,false,*ws,cand,best.data());
    std::cout<<"S4 original tile="<<t<<" size="<<len<<" pred="<<((best[1]>>2)&15)<<std::endl;
    auto ws2=std::make_unique<wide::detail::CodecWorkspace<double>>();
    sf::copy_tile_in<uint64_t>(raw.data(),3,dims,false,td,ws2->tile);
    std::vector<uint8_t> buf(73728); wide::SieveStats wide_stats;
    auto alt=wide::detail::encode_tile_core<double>(td.m,td.th,td.tw,td.td,3,swap,false,wide::SieveConfig{},*ws2,wide_stats,buf.data());
    if(t==63 && alt>=len) return 5;
    auto decoded=std::make_unique<sf::DecodeWorkspace<double>>(); size_t used=0; sf::SieveStats stats;
    if(sf::decode_tile_core<double>(buf.data(),alt,td.m,td.th,td.tw,td.td,3,swap,false,true,sf::SieveConfig{},*decoded,stats,used)!=sf::DecodeStatus::Ok || used!=alt) return 3;
    sf::copy_tile_in<uint64_t>(raw.data(),3,dims,false,td,ws->tile);
    if(memcmp(decoded->tile,ws->tile,td.m*8)) return 4;
    std::cout<<"alternative="<<alt<<" pred="<<((buf[1]>>2)&15)<<" verified by unmodified v3.1 decoder"<<std::endl;
  }
}

'''
    return build_run(tmp, 'witness', source, headers)


def instrument(headers):
    h = cardinality_copy(headers, 'if (reject(2, probe_u >= 232)) return false;')
    # Record actual visited gates, not hypothetical outcomes behind early exits.
    for i, expr in [(1, 'hits < 54'), (3, 'est_d10 > float(budget_bytes) * 1.08f'),
                    (4, 'lb_bytes >= float(budget_bytes)')]:
        h = replace_one(h, f'if ({expr}) return false;',
                        f'if (reject({i}, {expr})) return false;')
    expr = 'best_s23_len * 10 > m_act * sizeof(UT) * 5'
    h = replace_one(h, expr, f'!reject(5, !({expr}))')
    # Exclude the nested narrow-mode BPLANE call from the outer-mode audit.
    h = replace_one(h, 'size_t bp_len = 0;\n            if (try_bplane_encode<PT>',
                    'current->outer = true; size_t bp_len = 0;\n            if (try_bplane_encode<PT>')
    expr = 'est_bytes > float(budget_bytes) * 1.03f'
    h = replace_one(h, f'if ({expr})', f'if (current->outer ? reject(6, {expr}) : ({expr}))')
    for i, mode in enumerate(['f32_narrow', 'dict10', 'bplane']):
        key = f'++stats.n_{mode}_tried;'
        cond = 'if (current->outer) ' if i == 2 else ''
        h = replace_one(h, key, key + f' {cond}current->tried[{i}] = true;')
    for i, name in enumerate(['f32', 'd10', 'bp']):
        length = name + '_len'
        shorter = length + ' < best_s23_len'
        margin = f'beats_margin({length}, best_s23_len, 16)'
        h = replace_one(h, margin if i else shorter,
                        f'consider({i}, {shorter}, {margin if i else shorter})')
    for key in ['pos += encode_tile_core<PT>', 'size_t tlen = encode_tile_core<PT>']:
        h = replace_one(h, key, 'current = &trace.at(t); ' + key)
    key = 'const size_t footer_bytes = (n_tiles + 1) * 8 + 12;'
    return replace_one(h, key, 'trace.assign(n_tiles, Trace{}); ' + key)


def replay(tmp):
    headers = SRC / 'sievefp_v311'
    (tmp / 'compare.hpp').write_text(instrument(headers), encoding='utf8')
    bench = (SRC / 'bench_tpds_gate_ablation_copper.cpp').read_text(encoding='utf8')
    helpers = bench[bench.index('#include <algorithm>'):bench.index('struct ModeRes')]
    datasets = bench[bench.index('std::vector<DsSpec> all ='):bench.index('std::ofstream jout')]
    cpp = (HERE / 'audit.cpp.in').read_text(encoding='utf8')
    cpp = replace_one(replace_one(cpp, '// HELPERS', helpers), '// DATASETS', datasets)
    return build_run(tmp, 'gates', cpp, headers)


FIELDS = ('tiles bytes visited blocked overlapping extra_trials completed shorter accepted '
          'selected changed_tiles wins losses saved_bytes narrow_trials dict10_trials bplane_trials').split()


def summarize(output):
    result = {'cohorts': {}, 'groups': {}, 'datasets': {}, 'length_changes': []}
    for line in output.splitlines():
        kind, *parts = line.split()
        if kind == 'tile':
            name, arm, *nums = parts
            result['length_changes'].append([name, ARMS[int(arm)], *map(int, nums)])
            continue
        suite, group, name, arm, *nums = parts
        if kind != 'row' or len(nums) != len(FIELDS):
            raise ValueError(line)
        row = dict(zip(FIELDS, map(int, nums)), verified_frames=1)
        cohort = 'fresh' if suite == 'fresh' else 'primary'
        for level, key in [('datasets', name), ('groups', suite+'/'+group), ('cohorts', cohort)]:
            totals = result[level].setdefault(key, {}).setdefault(ARMS[int(arm)], {})
            for field, value in row.items():
                totals[field] = totals.get(field, 0) + value
    if len(result['datasets']) != 50:
        raise ValueError('Dataset count')
    for key, count, tiles in [('primary', 46, 210550), ('fresh', 4, 11122)]:
        rows = result['cohorts'][key]
        for arm in ARMS:
            r = rows[arm]
            if (r['verified_frames'], r['tiles']) != (count, tiles):
                raise ValueError((key, arm, r))
        for arm, expected in [('narrow_probe', (8, 0, 0, 0)), ('dict10_cardinality', (3, 3, 0, 1587))]:
            actual = tuple(rows[arm][k] for k in ('extra_trials', 'wins', 'losses', 'saved_bytes'))
            if actual != (expected if key == 'primary' else (0, 0, 0, 0)):
                raise ValueError((key, arm, actual))
    if result['cohorts']['primary']['default']['bytes'] != 3441182016:
        raise ValueError('Baseline bytes')
    return result


def main():
    pins = preflight()
    folder = ROOT / 'build' / 'review_gates'
    folder.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=folder) as tmp:
        tmp = Path(tmp)
        instrument(SRC / 'sievefp_v311')
        proof = witness(tmp)
        print(proof, flush=True)
        if not proof.startswith('S4 original tile=63 size=9491 pred=1\nalternative=8810 pred=9 verified'):
            raise ValueError('Witness mismatch')
        result = summarize(replay(tmp))
    result.update(sha256=pins, witness=proof.splitlines(), platform=platform.platform(),
                  cpu=platform.processor(), python=sys.version, requested_threads=8,
                  compiler=subprocess.check_output(['g++', '--version'], text=True).splitlines()[0])
    (HERE / 'summary.json').write_text(json.dumps(result, indent=2)+'\n', encoding='utf8')
    print(json.dumps(result['cohorts']))


if __name__ == '__main__':
    main()



