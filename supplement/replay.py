"""Offline replay of selected comparisons. Standard library only."""
import json, math, statistics as st
from pathlib import Path
D=json.loads(Path(__file__).with_name('measurements.json').read_bytes())
main=list(D['main'].values()); fresh=list(D['fresh'].values())
assert len(main)==44 and len(fresh)==4

def size(d,k):return d[k][0] if isinstance(d[k],list) else d[k]
def compare(rows,a,b):
    raw=sum(d['raw'] for d in rows)
    A,B=[sum(size(d,k) for d in rows) for k in (a,b)]
    wins=sum(size(d,a)<size(d,b) for d in rows)
    logs=[math.log(size(d,b)/size(d,a)) for d in rows]
    print(a,'vs',b,len(rows),'wins',wins,'bytes',A,B,'AggCR',round(raw/A,6),round(raw/B,6),'saving',B-A,'GeoCR ratio',round(math.exp(st.mean(logs)),6))
    if len(rows)==44:
        delta=2.016692199*st.stdev(logs)/math.sqrt(44) # t(.975,43)
        print('95% CI',*[round(math.exp(st.mean(logs)+s*delta),6) for s in [-1,1]])
    return wins
assert compare(main,'F4','F2')==43
assert compare(main,'F7','F4')==29
compare([d for d in main if d['external']],'F4','F2')
for j in (1,2):
    rates=[st.median(d['raw']/d[k][j]/1e9 for d in main) for k in ['F2','F4','F7']]
    print('F2 F4 F7 rates and F7/F4',*rates,rates[2]/rates[1])
for rows in [main,fresh]:
    for k in ('Pcodec_L8','Pcodec_L8_8K','FPcompress_speed','FPcompress_ratio'):compare(rows,'SieveFP_v311',k)
    compare(rows,'SieveFP_flat','Pcodec_L8_8K')
for k in ('pFPC_16','pFPC_20'):compare([d for d in main if k in d],'F7',k)
for rows in [fresh,[d for n,d in D['fresh'].items() if 'yearmsd' not in n]]:compare(rows,'S1','SharedLayout_BS_Zstd3_4M')
old=D['original']; groups=set(old)
print('Earlier NVMe pilot, not reported in the manuscript; ms',*[sum(st.median(d[i]) for d in old.values())*1000 for i in [0,1]],'wins',sum(st.median(a)<st.median(b) for a,b in old.values()))
new=D['balanced'];assert len(new)==126 and all(int(d['exact']) for d in new)
T={(d['dataset'],d['path'],int(d['round'])):int(d['total_ns']) for d in new}
paths=['raw','SF04','BSZstd3-64K']; rounds=range(1,7)
M=[[st.median(T[n,k,i] for i in rounds) for k in paths] for n in groups]
print('Balanced NVMe rerun (Table IX) ms',*[sum(c)/1e6 for c in zip(*M)],'wins',sum(a<b for _,a,b in M),'round wins',sum(T[n,paths[1],i]<T[n,paths[2],i] for n in groups for i in rounds))
for key,k,label,count in [('server','mode','name',1),('matched','method','dataset',7)]:
    for m in sorted({d[k] for d in D[key]}):
        sets=[[d for d in D[key] if d[k]==m and d[label]==n] for n in groups]
        assert all(len(g)==count for g in sets)
        raw=sum(int(g[0]['raw']) for g in sets);assert raw==3001926056
        print(key,m,'batch GB/s',*[raw/sum(st.median(int(d[t]) for d in g) for g in sets) for t in ('enc_ns','dec_ns')])
