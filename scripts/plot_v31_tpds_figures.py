"""Plot only measured comparisons in the current TPDS manuscript."""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import ScalarFormatter
from summarize_tpds_revision_results import analyze, ROOT, SF, BS

OUT=ROOT/'paper/figures'
COL=['#074e76','#c54f12','#297954','#726490']
plt.rcParams.update({'font.size':8,'axes.labelsize':8,'legend.fontsize':7.4,
    'axes.spines.right':False,'axes.spines.top':False,'axes.axisbelow':True,
    'pdf.fonttype':42,'axes.linewidth':.55,'xtick.major.width':.5,'ytick.major.width':.5})


def save(fig,name,png=False):
    fig.savefig(OUT/(name+'.pdf'),metadata={'CreationDate':None,'ModDate':None})
    if png: fig.savefig(OUT/(name+'.png'),dpi=220)
    plt.close(fig)


def layout(x):
    rows=[d['methods'] for d in x['review']['modern']['datasets'] if d['suite']!='fresh_ood_v311']
    def ratio(r,key):return r['Pcodec_L8_8K']['comp_bytes']/r[key]['comp_bytes']
    rows.sort(key=lambda t:ratio(t,'SieveFP_v311'))
    fig,ax=plt.subplots(figsize=(3.44,2.25),layout='constrained')
    ax.axhline(1,color='#333333',lw=.8,ls='--')
    for i,(k,title,marker) in enumerate([('SieveFP_v311','Shaped','o'),('SieveFP_flat','Flat','x')]):
        ax.scatter(range(1,45),[ratio(t,k) for t in rows],s=14,lw=.9,c=COL[i],marker=marker,label=title,zorder=3)
    ax.set_yscale('log',base=2)
    ax.set_yticks([.5,.75,1,1.5,2,3,4],['0.5','0.75','1','1.5','2','3','4'])
    ax.set_xticks([1,10,20,30,40,44]);ax.grid(axis='y',alpha=.23)
    ax.set_xlabel('Array rank by shaped ratio');ax.set_ylabel('CR relative to indexed Pcodec')
    ax.legend(frameon=False,loc='upper left')
    save(fig,'fig1_pareto_all44')


def curves(data,labels,panels,xticks,name):
    fig,axes=plt.subplots(1,len(panels),figsize=(7.1,2.34),layout='constrained')
    for ax,(ylabel,metric) in zip(axes,panels):
        for i,(key,label) in enumerate(labels.items()):
            pairs=sorted((int(k),metric(z)) for k,z in data[key].items())
            ax.plot(*zip(*pairs),color=COL[i],marker='os^D'[i],ls=['-','--','-.',':'][i],
                    lw=1.3,markersize=3,label=label)
        ax.set_xscale('log',base=2)
        ax.set_xticks([v[0] for v in pairs],[str(v[0]) for v in pairs])
        ax.tick_params(axis='x',labelsize=7)
        ax.set_xlabel(xticks);ax.set_ylabel(ylabel);ax.grid(axis='y',alpha=.25)
        if 'Point' in ylabel: ax.set_yscale('log')
    fig.legend(*axes[0].get_legend_handles_labels(),ncols=4,loc='outside upper center',frameon=False)
    save(fig,name)


def granularity(x):
    rows=x['review']['granularity']['local_linear_BS_Zstd3']
    data={k:{z['Ki_elements']:z for z in v['rows']} for k,v in rows.items()}
    labels={'db_rent_c99_f64':'Rent','db_gov26_f64':'Gov26 (sparse)',
            'blind3_sci_cesm_0_f32':'CESM','sci_exaalt_xx_f32':'EXAALT'}
    for v in data.values():
        for z in v.values():z['normalized']=z['CR']/v[8]['CR']
    curves(data,labels,[('CR relative to 8K',lambda t:t['normalized']),
                        ('6T encode (GB/s)',lambda t:t['runs']['6']['enc_GBs']),
                        ('Point P50 (microseconds)',lambda t:t['point']['p50_us'])],
           'Block size (Ki elements)','fig2_factorial_oracle')


def scaling(x):
    labels={SF:'SieveFP',BS:'BS + Zstd-3, 64 KiB','BS_Zstd3_MT_4M':'BS + Zstd-3, 4 MiB',
            'Zstd3_MT_4M':'Zstd-3, 4 MiB'}
    curves(x['io']['rates'],labels,[('Encode (GB/s)',lambda t:t['enc']),
                                   ('Decode (GB/s)',lambda t:t['dec'])],
           'Guest threads','fig3_epyc9k65_scaling')


def access(x):
    rows=[r for r in x['review']['access']['cases'] if r['shape']=='range']
    fig,axes=plt.subplots(1,2,figsize=(7.1,2.5),sharey=True,layout='constrained')
    for ax,z in zip(axes,rows):
        case=z['pooled']
        for j,(key,title) in enumerate([('bbox_over_minimal','BBox / Minimal'),('minimal_over_bs','Minimal / linear BS')]):
            keys=['p50','p95','p99','p999']
            ratios=[case['ratio'][key][k] for k in keys]
            ci=[case['ratio_ci95'][key][k] for k in keys]
            err=[[abs(t[j]-r) for t,r in zip(ci,ratios)] for j in [0,1]]
            ax.errorbar([v-.07+.14*j for v in range(4)],ratios,yerr=err,label=title,
                        lw=1.2,color=COL[j],marker='os'[j],ms=4,capsize=3,ls='none')
        ax.set_yscale('log');ax.grid(axis='y',alpha=.22);ax.axhline(1,color='#333',ls='--',lw=.75)
        ax.set_xticks(range(4),['P50','P95','P99','P99.9']);ax.set_xlim(-.43,3.43)
        ax.set_yticks([1,2,5,10,20,50,100]);ax.yaxis.set_major_formatter(ScalarFormatter())
        ax.set_xlabel('Copper-d2x' if 'copper' in z['dataset'] else 'Astro-MHD')
    axes[0].set_ylabel('Latency ratio (log scale)')
    fig.legend(*axes[0].get_legend_handles_labels(),loc='outside upper center',ncols=2,frameon=False)
    save(fig,'fig4_ra_o1_latency',True)


if __name__=='__main__':
    data=analyze()
    for f in (layout,granularity,scaling,access): f(data)
