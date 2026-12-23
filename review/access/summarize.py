import numpy as np

METHODS = [('minimal','mt'),('bbox','bt'),('bs','zt')]
Q = [.5,.95,.99,.999]
LABELS = ['p50','p95','p99','p999']


def quantiles(x):
    return dict(zip(LABELS, np.round(x,5).tolist()))


def report(rows, rng=None):
    lat = np.stack([rows[m] for m,_ in METHODS],axis=1)/1000
    if not np.all(lat>=0):
        raise ValueError('negative duration')
    qs = np.quantile(lat,Q,axis=0)
    data = dict(n=len(rows),wraps=int(rows['wrap'].sum()) if rows['shape'][0]=='range' else None)
    for i,(method,key) in enumerate(METHODS):
        data[method] = dict(us=quantiles(qs[:,i]),zero_ticks=int((lat[:,i]==0).sum()),
                            mean_blocks=round(float(rows[key].mean()),5),
                            max_blocks=int(rows[key].max()))
    ratios = qs[:,[1,0]] / qs[:,[0,2]]
    names = ['bbox_over_minimal','minimal_over_bs']
    data['ratio'] = {name:quantiles(ratios[:,i]) for i,name in enumerate(names)}
    if rng is not None:
        # Resample query triples jointly within each seed, keeping seed weights fixed.
        groups = [np.flatnonzero(rows['seed']==s) for s in np.unique(rows['seed'])]
        draws = []
        for _ in range(500):
            ix = np.concatenate([rng.choice(g,len(g)) for g in groups])
            b = np.quantile(lat[ix],Q,axis=0)
            draws.append(b[:,[1,0]] / b[:,[0,2]])
        bounds = np.quantile(draws,[.025,.975],axis=0)
        data['ratio_ci95'] = {name:{label:np.round(bounds[:,j,i],5).tolist()
                                for j,label in enumerate(LABELS)} for i,name in enumerate(names)}
    return data


def summarize(csv):
    a = np.genfromtxt(csv,delimiter=',',names=True,dtype=None,encoding='ascii')
    rng = np.random.default_rng(4021)
    cases = []
    for ds,box in [('copper_d2x','rectangle'),('astro_mhd','subvolume')]:
        for shape in ('point','range',box):
            rows = a[(a['dataset']==ds)&(a['shape']==shape)]
            seeds = {}
            n = 360 if shape==box else 7002
            for s in [20261215,20261216,20261217]:
                subset = rows[rows['seed']==s]
                if len(subset)!=n:
                    raise ValueError('missing queries')
                seeds[str(s)] = report(subset)
            cases.append(dict(dataset=ds,shape=shape,dhw=[int(rows[k][0]) for k in 'dhw'],
                              pooled=report(rows,rng),by_seed=seeds))
    if len(a)!=sum(c['pooled']['n'] for c in cases):
        raise ValueError('unexpected queries')
    return dict(numpy=np.__version__,methods=['v311 minimal','v311 naive bbox','BS+Zstd1-64KiB selective unsplit'],
                units='microseconds per query, linear quantiles; p999 = 99.9%',
                bootstrap='paired query triples within seed, percentile 95%, 500 draws, RNG 4021; conditional on run',
                warmups_per_method_seed_case=12,verified_measured_outputs=int(3*len(a)),
                validation='all bytes vs raw including warmups; all six orders equally represented',
                spatial='one range per x row, no cache or dedup; blocks count repeated visits',
                wraps='linear range crossing a copper row or astro plane',cases=cases)


if __name__ == '__main__':
    import json
    from pathlib import Path
    here = Path(__file__).resolve().parent
    stored = json.loads((here/'summary.json').read_text(encoding='utf-8'))
    replay = summarize(here/'samples.csv')
    if stored['cases'] != replay['cases'] or stored['verified_measured_outputs'] != replay['verified_measured_outputs']:
        raise SystemExit('Quantiles or confidence intervals differ; check samples and NumPy version.')
    print('Reproduced all quantiles and intervals:', replay['verified_measured_outputs'], 'outputs')
