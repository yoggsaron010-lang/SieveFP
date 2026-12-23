#!/usr/bin/env python3
"""Recompute the paper's descriptive statistics from saved measurements.

No raw arrays, compiled code or third-party Python packages are required. This
is a log replay, not a substitute for the experiments under review/*/run.py.
"""
import argparse
from collections import defaultdict
import json
from math import ceil, exp, log, sqrt
from pathlib import Path
from statistics import mean, median, stdev

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / 'results'
SERVER = 'epyc9k65_128t/server_out/'
SF, BS = 'SieveFP_v31_SF04', 'BS_Zstd3_MT_64K'
FRESH_BASE = 'SharedLayout_BS_Zstd3_4M'


def read(name):
    return json.loads((DATA / (name + '.json')).read_text(encoding='utf-8'))


def keyed(rows, key='name'):
    items = {x[key]: x for x in rows}
    if len(items) != len(rows):
        raise ValueError('Duplicate observation in ' + key)
    return items


def stats(log_ratios):
    """Two-sided signed-rank randomization test, excluding zeros, with midranks.

    Use doubled ranks so that tied observations have integer weights. The
    interval is a separate t interval for the mean log ratio, not an inverted
    signed-rank test. Critical values cover the reported sample sizes.
    """
    n = len(log_ratios)
    ranked = sorted((abs(d), d > 0) for d in log_ratios if d)
    inc = []
    i = 0
    while i < len(ranked):
        j = i + 1
        while j < len(ranked) and ranked[j][0] == ranked[i][0]:
            j += 1
        inc.extend([(i+1+j, positive) for _, positive in ranked[i:j]])
        i = j
    target = min(sum(w for w, s in inc if s == sign) for sign in (False, True))
    ways = [1] + [0]*target
    for rank, _ in inc:
        for j in range(target, rank-1, -1):
            ways[j] += ways[j-rank]
    p = min(1., 2*sum(ways) / 2**len(inc))
    mu = mean(log_ratios)
    crit = {20: 2.0930, 21: 2.0860, 22: 2.0796, 23: 2.0739, 36: 2.0301,
            37: 2.0281, 42: 2.0195, 44: 2.0167, 46: 2.0141}.get(n)
    ci = None
    if crit:
        delta = crit * stdev(log_ratios) / sqrt(n)
        ci = [exp(mu-delta), exp(mu+delta)]
    return dict(wins=sum(x>0 for x in log_ratios), ties=n-len(inc),
                losses=sum(x<0 for x in log_ratios), geo_ratio=exp(mu), ci=ci, p=p)


def metric(rows, enc='enc_s', dec='dec_s'):
    """Rows are (raw length, measured configuration). No rounded CR fields."""
    total = sum(b for b, _ in rows)
    packed = sum(x['comp_bytes'] for _, x in rows)
    out = dict(n=len(rows), bytes=packed, agg=total/packed,
               geo=exp(mean(log(b/x['comp_bytes']) for b, x in rows)))
    for label, key in [('enc', enc), ('dec', dec)]:
        if key:
            times = [median(x[key]) for _, x in rows]
            out[label] = median(b/1e9/t for (b, _), t in zip(rows, times))
            out[label+'_s'] = sum(times)
    return out


def group(name):
    for key, ids in {'cms': ['db_cms1_f64', 'db_cms9_f64', 'db_cms25_f64'],
                     'cesm': [f'blind3_sci_cesm_{i}_f32' for i in range(3)],
                     'copper': [f'blind3_sci_copper_d{i}x_f32' for i in [1, 2]],
                     'exaalt': ['sci_exaalt_xx_f32', 'sci_exaalt_zz_f32'],
                     'hst': ['hst_wfc3_ir_f32', 'hst_wfc3_uvis_f32']}.items():
        if name in ids:
            return key
    return name


def compare(series, method, ref, names):
    ratios = defaultdict(list)
    for name in names:
        row = series[name]
        ratios[group(name)].append(log(row[method]['comp_bytes']/row[ref]['comp_bytes']))
    return {**stats([x for v in ratios.values() for x in v]),
            'clusters': stats([mean(v) for v in ratios.values()])}


def systems(fac):
    server = read(SERVER+'scaling_clang_native_close')
    scaling = keyed(server['scaling'], 'dataset')
    io = keyed(read('v311_e2e_storage_io')['datasets'])
    if scaling.keys() != io.keys():
        raise ValueError('Storage and EPYC suites differ')
    cells = {d: {k: keyed(v, 'threads') for k, v in x['methods'].items()}
             for d, x in scaling.items()}
    rates = {}
    sample = next(iter(cells.values()))
    for method in sample:
        rates[method] = {str(t): metric([(scaling[d]['orig_bytes'], c[method][t])
                                         for d, c in cells.items()]) for t in sample[method]}
    rows = []
    for d, x in io.items():
        a, b = cells[d][SF][64], cells[d][BS][64]
        if not (x['sf_exact'] and x['z3_exact'] and x['raw_bytes']==scaling[d]['orig_bytes']):
            raise ValueError('Unmatched exactness/size: '+d)
        dt = median(a['dec_s'])-median(b['dec_s'])
        saved = b['comp_bytes']-a['comp_bytes']
        rows.append(dict(name=d, tiles=fac[d]['oracle']['n_tiles'],
                         chunks=ceil(x['raw_bytes']/4194304), raw=x['raw_bytes'],
                         sf_s=median(x['sf_direct_e2e_s']), bs_s=median(x['z3_direct_e2e_s']),
                         ep_saved=saved, ep_dt=dt, break_even=saved/1e9/dt if dt>0 else None,
                         scaling=median(cells[d][SF][1]['dec_s'])/median(a['dec_s'])))
    sf = sum(x['sf_s'] for x in rows)
    bs = sum(x['bs_s'] for x in rows)
    raw = sum(x['raw'] for x in rows)
    delta = sum(x['ep_dt'] for x in rows)
    cover = sum(x['ep_saved'] for x in rows)
    phases = {k:sum(median(x[k]) for x in io.values()) for k in
              ('sf_direct_read_s','sf_mem_dec_s','z3_direct_read_s','z3_mem_dec_s','raw_direct_s')}
    # Repeat-level stress test: choose the same repeat index across all inputs
    # within one method. This is a sensitivity range, not a confidence interval.
    deltas = [sum(c[SF][64]['dec_s'][i]-c[BS][64]['dec_s'][j] for c in cells.values())
              for i in range(3) for j in range(3)]
    return dict(rates=rates, stream=server['stream_triad'], sets=rows, raw=raw,
                repeat_crossings=[cover/1e9/v if v>0 else None for v in deltas],
                wins=sum(x['sf_s']<x['bs_s'] for x in rows), speedup=bs/sf, sf_s=sf, bs_s=bs,
                sf_gbs=raw/1e9/sf, bs_gbs=raw/1e9/bs, phases=phases,
                scaling=rates[SF]['64']['dec']/rates[SF]['1']['dec'],
                paired_scaling=median(x['scaling'] for x in rows),
                break_even=cover/1e9/delta if delta>0 else None)


def analyze():
    fac = keyed(read('v31_factorial_all46')['datasets'])
    fp = keyed(read('v311_fpcompress_all46')['datasets'])
    pc = keyed(read('v311_pcodec_all46')['datasets'])
    lomo = keyed(read('v311_gate_ablation_copper')['datasets'])
    fresh = keyed(read('v311_fresh_ood_s1_f7')['datasets'])
    core = keyed([x for suite in ('fcbench22','external_ood','blind_v3')
                  for x in read('v31_fair_sota_'+suite)['datasets']])
    if len(fac)!=46 or len(fresh)!=4 or any(x.keys()!=fac.keys() for x in [core,fp,pc,lomo]):
        raise ValueError('Dataset set mismatch')
    ns = [n for n,x in fac.items() if x['group']!='DB_SPARSE']
    fc = [n for n in ns if fac[n]['suite']=='fcbench22']
    ext = [n for n in ns if n not in fc]
    if (len(ns),len(fc),len(ext)) != (44,22,22):
        raise ValueError('Unexpected partition')
    raw = {d:x['orig_bytes'] for d,x in fac.items()}
    base = {d:keyed(x['results'],'method') for d,x in core.items()}
    modern = {d:dict(fp[d]['methods'],**pc[d]['methods']) for d in fac}
    pipe = {d:{k[:2]:v for k,v in x['cells'].items()} for d,x in fac.items()}
    for d in fac:
        if not all(x[d]['orig_bytes']==raw[d] for x in (core,fp,pc,lomo)):
            raise ValueError('Mismatched input length: '+d)
        lengths = [pipe[d]['F7']['comp_bytes'], base[d][SF]['comp_bytes'],
                   modern[d]['SieveFP_v311']['comp_bytes'],lomo[d]['modes']['F7_v311_default']['comp_bytes']]
        if len(set(lengths))!=1 or not all(c['bit_exact'] for c in
                [*pipe[d].values(),*modern[d].values(),fac[d]['oracle'],base[d][SF]]):
            raise ValueError('Inconsistent streams or round trip: '+d)
    result = dict(nonsparse_bytes=sum(raw[d] for d in ns),
                  pipeline={k:metric([(raw[d],pipe[d][k]) for d in ns]) for k in pipe[ns[0]]},
                  paired={}, modern={}, core={}, common={}, lomo={})
    for x,y in [('F2','F4'),('F4','F7'),('F6','F7'),('S3','F7')]:
        effect = compare(pipe,x,y,ns)
        for t in ['enc_s','dec_s']:
            effect[t+'_wins'] = sum(median(pipe[d][y][t])<median(pipe[d][x][t]) for d in ns)
        result['paired'][x+':'+y]=effect
    ref=[fac[d]['oracle'] for d in ns]
    result['tile_reference'] = dict(n_tiles=sum(x['n_tiles'] for x in ref),
        length_ties=sum(x['n_exact_match'] for x in ref), wall_s=sum(x['wall_s_mt'] for x in ref),
        **metric([(raw[d],fac[d]['oracle']) for d in ns],None,None))
    for suite,sub in [('fc',fc),('ns',ns),('external',ext),('all',list(fac))]:
        table = result['core'][suite] = {}
        for key in base[sub[0]]:
            app=[d for d in sub if base[d][key]['applicable']]
            good=[d for d in app if base[d][key]['bit_exact']]
            if not good:
                continue
            table[key]=dict(applicable=len(app), **metric([(raw[d],base[d][key]) for d in good]),
                            **compare(base,key,SF,good))
            if key=='ALP':
                result['common'][suite]=metric([(raw[d],base[d][SF]) for d in good])
        mtable = result['modern'][suite]={}
        for key in modern[sub[0]]:
            rows = [(raw[d],modern[d][key]) for d in sub]
            mt = 'enc_1t' in rows[0][1]
            row=metric(rows,'enc_1t','dec_1t') if mt else metric(rows)
            if mt:
                parallel=metric(rows,'enc_16t','dec_16t')
                row.update(enc16=parallel['enc'],dec16=parallel['dec'])
            mtable[key]=dict(**row,**compare(modern,key,'SieveFP_v311',sub))
        result['lomo'][suite]={k:metric([(raw[d],lomo[d]['modes'][k]) for d in sub])
                               for k in lomo[sub[0]]['modes']}
    result['negative_cases'] = {
        d: sorted(k for k,t in rows.items() if t['bit_exact'] and t.get('applicable',True)
                  and t['comp_bytes'] < rows[SF]['comp_bytes']) for d,rows in base.items()
    }
    result['negative_cases'] = {k:v for k,v in result['negative_cases'].items() if v}
    result['fresh']={k:metric([(x['orig_bytes'],x['modes'][k]) for x in fresh.values()])
                     for k in next(iter(fresh.values()))['modes']}
    result['fresh_omit']={}
    for d,x in fresh.items():
        def rest(k):
            return result['fresh'][k]['bytes']-x['modes'][k]['comp_bytes']
        result['fresh_omit'][d]=rest(FRESH_BASE)/rest('S1')
    result['fresh_sets']=fresh_summary={}
    for d,x in fresh.items():
        fresh_summary[d]={k:x['orig_bytes']/v['comp_bytes'] for k,v in x['modes'].items()}
        fresh_summary[d]['saved']=x['modes'][FRESH_BASE]['comp_bytes']-x['modes']['S1']['comp_bytes']
    result['pco_savings'] = {d:modern[d]['Pcodec_L8']['comp_bytes']-modern[d]['SieveFP_v311']['comp_bytes'] for d in ns}
    result['alp_diffs']={x['dataset']:x['total_diff_elems'] for x in read('v311_alp_repro')['datasets']}
    result['ra']=keyed(read('v311_ra_stratified')['datasets'],'dataset')
    result['io']=systems(fac)
    # Keep analysis of historical logs usable without experimental binaries.
    result['review']={}
    for k in ('gates','backend','access','granularity','modern','storage','threads'):
        source=ROOT/'review'/k/'summary.json'
        if source.exists():
            result['review'][k]=json.loads(source.read_text(encoding='utf-8'))
    if 'modern' in result['review']:
        actual=keyed(result['review']['modern']['datasets'])
        if set(actual)!=set(ns)|set(fresh):
            raise ValueError('Native comparison cohort mismatch')
        for d in actual:
            m=actual[d]['methods']
            if not all(y['bit_exact'] for y in m.values()):
                raise ValueError('Native round trip failed: '+d)
            p=m['Pcodec_L8_8K']
            if p['index_bytes']!=24+8*p['n_tiles'] or p['comp_bytes']!=p['index_bytes']+p['payload_bytes']:
                raise ValueError('Bad index accounting: '+d)
            if d in ns and any(m[k]['comp_bytes']!=modern[d][k]['comp_bytes'] for k in ('SieveFP_v311','Pcodec_L8','Pcodec_L8_8K')):
                raise ValueError('Native/archived length mismatch: '+d)
        result['flat_vs_pco']=compare({d:actual[d]['methods'] for d in ns},
                                      'Pcodec_L8_8K','SieveFP_flat',ns)
    return result


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--json', action='store_true',help='emit the complete machine-readable summary')
    args=parser.parse_args()
    data=analyze()
    if args.json:
        print(json.dumps(data,indent=2,allow_nan=False))
    else:
        for key in ['pipeline','tile_reference','modern','fresh','fresh_omit','lomo','alp_diffs','io']:
            print(key, json.dumps(data[key],indent=2,allow_nan=False))
        print('Additional experiment logs:', ', '.join(data['review']))
        if 'flat_vs_pco' in data:
            print('Matched contiguous restarts:', data['flat_vs_pco'])
