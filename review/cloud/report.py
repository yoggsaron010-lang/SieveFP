"""Recompute from plan.json + raw/*.json using only standard Python."""
import hashlib
import json
from collections import defaultdict
from pathlib import Path
from statistics import median, pstdev, mean
import math
import sys


def save(path,obj):
    temp=path.with_suffix('.partial')
    temp.write_text(json.dumps(obj,indent=1,allow_nan=False)+'\n',encoding='utf8')
    temp.replace(path)


def need(cond,label):
    if not cond:raise ValueError(label)


def validate(j,z):
    label=j['id']
    need(z['job']==j and len(z['samples'])==j['rounds']+1,label)
    first=z['samples'][0]
    for r,s in enumerate(z['samples']):
        need(s['round']==r and s['exact'] is True and s['raw']==j['raw'] and s['team_probe']==j['threads'],label)
        need(all(type(s[k]) is int and s[k]>0 for k in ('enc_ns','dec_ns','compressed','rss')),label)
        need((s['compressed'],s['xxh64'])==(first['compressed'],first['xxh64']),label)
        if j['exe']!='controls' and j['reference']:
            need(s['compressed']==j['reference'],'SF04 differs from archived byte count: '+label)
        if j['exe'] not in ('profile','loads'):continue
        for side in ('enc','dec'):
            lanes=s[side+'_lane']
            need(len(lanes)==j['threads'] and sum(t[1] for t in lanes)==j['raw'],label)
            need(all(tiles>=0 and size>=0 and 0<=io<=work<=finish<=s[side+'_ns']
                     for tiles,size,work,io,finish in lanes),label)
            need(0<=s[side+'_plan_ns']<=s[side+'_ns'],label)
        need(sum(t[0] for t in s['enc_lane'])==sum(t[0] for t in s['dec_lane'])>0,label)
        need(s['enc_team_ns']+s['enc_plan_ns']+s['prefix_ns']+s['pack_ns']<=s['enc_ns'],label)
        need(s['dec_team_ns']+s['dec_plan_ns']<=s['dec_ns'],label)


def metrics(s):
    values={k:v for k,v in s.items() if k.endswith('_ns')}
    for side,io in [('enc','gather'),('dec','scatter')]:
        if side+'_lane' not in s:continue
        rows=s[side+'_lane'];times=[t[2] for t in rows];done=[t[4] for t in rows if t[0]]
        values.update({side+'_active':len(done),side+'_tiles':sum(t[0] for t in rows),
                       side+'_tile_work_ns':sum(times),io+'_work_ns':sum(t[3] for t in rows),
                       side+'_work_cv':pstdev(times)/mean(times),
                       side+'_finish_gap_ns':max(done)-median(done)})
    return values


def summarize(folder):
    plan=json.loads((folder/'plan.json').read_text())
    jobs=plan['jobs'];ids={j['id'] for j in jobs}
    need(len(ids)==len(jobs) and ids=={p.stem for p in (folder/'raw').glob('*.json')},'missing/extra job')
    need(len(jobs)==(80 if plan['smoke'] else 570),'wrong plan size')
    sizes={};groups=defaultdict(list);details={};refs={};checks={};nr=0
    for j in jobs:
        key=j['id'];p=folder/'raw'/(key+'.json');buf=p.read_bytes()
        checks[key]=hashlib.sha256(buf).hexdigest()
        z=json.loads(buf);validate(j,z);nr+=len(z['samples'])
        s=z['samples'][0];m=j['mode'];name=j['name'];nt=j['threads'];policy=j['policy'];copies=j['copies']
        idx=(name,copies,m if j['exe']=='controls' else 'sf04')
        tag=(s['compressed'],s['xxh64'])
        need(sizes.setdefault(idx,tag)==tag,'different frame fingerprint: '+key)
        measures=[metrics(sample) for sample in z['samples'][1:]]
        row={k:median(a[k] for a in measures) for k in measures[0]}
        row.update(rss_peak=max(a['rss'] for a in z['samples']),raw=j['raw'],compressed=s['compressed'])
        if j['exe'] in ('profile','loads'):row['col_demux']=s['col_demux']
        details[key]=row
        refs[name,nt,m,policy,copies]=row
        groups[j['phase'],nt,m,policy,copies].append(row)
    for j in jobs:
        if j['mode'] not in ('profile','loads'):continue
        row=details[j['id']]
        base='sched' if j['mode']=='loads' else 'v311'
        ref=refs[j['name'],j['threads'],base,j['policy'],1]
        for side in ('enc','dec'):
            row[side+'_trace_to_plain']=row[side+'_ns']/ref[side+'_ns']
    batches=[]
    for (phase,nt,m,policy,copies),rows in sorted(groups.items()):
        raw=sum(d['raw'] for d in rows);cb=sum(d['compressed'] for d in rows)
        need(len(rows)==(1 if phase=='stress' else len(plan['inputs'])),'incomplete batch')
        agg=dict(phase=phase,mode=m,threads=nt,policy=policy,copies=copies,arrays=len(rows),
                 input_bytes=raw,compressed_bytes=cb,agg_cr=raw/cb,rss_max=max(d['rss_peak'] for d in rows))
        for side in ('enc','dec'):
            agg[side+'_batch_GBps']=raw/sum(d[side+'_ns'] for d in rows)
            agg[side+'_median_GBps']=median(d['raw']/d[side+'_ns'] for d in rows)
        batches.append(agg)
    return dict(smoke=plan['smoke'],jobs=len(jobs),verified_roundtrips=nr,sha256=checks,batches=batches,details=details)


if __name__=='__main__':
    d=Path(sys.argv[1]);computed=summarize(d)
    need(computed==json.loads((d/'summary.json').read_text()),'summary mismatch')
    print('Verified',computed['jobs'],'jobs;',computed['verified_roundtrips'],'byte comparisons; smoke:',computed['smoke'])
