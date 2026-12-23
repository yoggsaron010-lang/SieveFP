"""Validate completed runs and aggregate medians. No historical timings used."""
from pathlib import Path
from statistics import median
import json, sys, shutil, math

HERE=Path(__file__).resolve().parent
BASE=HERE if '--saved' in sys.argv else HERE.parents[1]/'build/backend'
ARMS={'online':['native_on','zstd_on','native_off','zstd_off'],'replay':['native','zstd']}
COUNTERS='tiles bp_tried d10_tried f32_tried bp_won d10_won f32_won raw'.split()
CAP='tiles streams input_B dictionary_with_headers_B dict plane d10_low d10_high split_high mask'.split()
env=json.loads((BASE/'environment.json').read_text())
records={}
versions=set()
for line in (BASE/'raw.txt').read_text().splitlines():
    tag,*a=line.split()
    if tag=='dataset':
        name,group,kind,path,dims=a
        assert name not in records
        data=records[name]=dict(group=group,dtype=kind,dims=list(map(int,dims.split(','))),online={},replay={})
        idx=len(records)-1
    elif tag=='version': versions.add(tuple(a))
    elif tag=='capture':
        data[tag]=dict(zip(CAP,map(int,a),strict=True))
    else:
        arms=ARMS[tag]
        r,slot,arm,size,out=map(int,a[:5]); enc,dec=map(float,a[5:7])
        assert slot in range(len(arms)) and arm==(idx+r+slot)%len(arms)
        assert enc>0 and dec>0 and size>0 and out>0
        res=data[tag].setdefault(arms[arm],dict(samples=[]))
        assert len(res['samples'])==r
        static=dict(input_B=size,output_B=out)
        if tag=='online':
            assert size==math.prod(data['dims'])*(4 if kind=='f32' else 8)
            static.update(zip(COUNTERS,map(int,a[7:]),strict=True))
        else: assert size==data['capture']['input_B']
        for k,v in static.items(): assert res.setdefault(k,v)==v
        res['samples'].append((enc,dec))
assert len(records)==44 and len(versions)==1
env['zstd'],nt=versions.pop(); env['threads']=int(nt)
for data in records.values():
    c=data['capture']
    assert c['streams']==sum(c[k] for k in CAP[4:]) and c['d10_low']==c['d10_high']
    for tag,arms in ARMS.items():
        assert set(data[tag])==set(arms if tag=='online' or c['streams'] else [])
        for res in data[tag].values():
            assert c['tiles']==res.get('tiles',c['tiles'])
            samples=res.pop('samples'); assert len(samples)==4
            res['enc_s'],res['dec_s']=map(median,zip(*samples))


def aggregate(tag,arm):
    rows=[d[tag][arm] for d in records.values() if arm in d[tag]]
    sums={k:sum(row[k] for row in rows) for k in rows[0]}
    sums['datasets']=len(rows)
    sums['input_over_output']=sums['input_B']/sums['output_B']
    for op in ['enc','dec']:
        sums[op+'_GBps']=sums['input_B']/1e9/sums[op+'_s']
        sums[op+'_median_dataset_GBps']=median(row['input_B']/1e9/row[op+'_s'] for row in rows)
    return sums


summary={tag:{a:aggregate(tag,a) for a in arms} for tag,arms in ARMS.items()}
assert summary['online']['native_on']['input_B']==8644269860
summary['capture']={k:sum(d['capture'][k] for d in records.values()) for k in CAP}
summary['ratios']={}
for tag,x,y in [('online','native_on','zstd_on'),('online','native_off','zstd_off'),
                ('online','native_on','native_off'),('online','zstd_on','zstd_off'),('replay','native','zstd')]:
    u,v=summary[tag][x],summary[tag][y]
    ratio=summary['ratios'][x+'_over_'+y]={k:u[k]/v[k] for k in ['output_B','enc_GBps','dec_GBps']}
    for op in ['enc_s','dec_s']:
        pairs=[d[tag][y][op]/d[tag][x][op] for d in records.values() if x in d[tag]]
        ratio[op[:3]+'_median_paired_speedup']=median(pairs)
        ratio[op[:3]+'_faster_count']=sum(t>1 for t in pairs)
print(json.dumps(summary,indent=2))
summary.update(environment=env,rounds=4,all_roundtrips_byte_exact=True,datasets=records)
if BASE!=HERE:
    for file in ['raw.txt','environment.json']: shutil.copyfile(BASE/file,HERE/file)
(HERE/'summary.json').write_text(json.dumps(summary,indent=2)+'\n',encoding='utf8')
