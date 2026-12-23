"""Render the two sensitivity figures from recorded sizes and measured rounds only."""
import argparse
from pathlib import Path

from tpds_sensitivity import check, server, sizes

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
BLUE, ORANGE, GREEN = '#074e76', '#ba4b11', '#297954'
STYLE = {'font.size': 7.1, 'axes.titlesize': 7.7, 'axes.titleweight': 'bold',
         'axes.spines.right': False, 'axes.spines.top': False, 'axes.linewidth': .55,
         'axes.axisbelow': True, 'axes.unicode_minus': True, 'pdf.fonttype': 42,
         'xtick.major.size': 2, 'ytick.major.size': 2, 'xtick.major.width': .55,
         'ytick.major.width': .55, 'xtick.major.pad': 2, 'ytick.major.pad': 2}


def panels():
    fig, axes = plt.subplots(1, 2, figsize=(3.46, 1.94), layout='constrained')
    for ax in axes:
        ax.grid(axis='y', color='#dddddd', lw=.5)
    return fig, axes


def layout_figure(external, ranks):
    fig, (left, right) = panels()
    groups = list(ranks.values())
    for shift, name, title, color, hatch in [(-.19,'shaped_wins','Shaped',BLUE,''),
                                            (.19,'flat_wins','Flat',ORANGE,'///')]:
        counts = [group[name] for group in groups]
        bars = left.bar([i+shift for i in range(3)], counts, width=.36,
                        color=color, hatch=hatch, edgecolor='white', linewidth=.25, label=title)
        left.bar_label(bars, padding=1, fontsize=7)
    left.set_xticks(range(3), [f'{i}D\n(n={g["n"]})' for i,g in enumerate(groups, 1)])
    left.set(ylim=(0, 16), yticks=[0, 4, 8, 12, 16], title='Smaller files (count)')
    left.legend(loc='upper center', ncols=2, handlelength=.9, handletextpad=.35,
                borderaxespad=.12, columnspacing=.7, fontsize=6.7, frameon=False)

    top = external['top_two_saved_bytes']
    heights = [top['sci_qmcpack_einspline_f32'], top['blind3_sci_copper_d2x_f32'],
               external['without_top_two']['net_saved_bytes']]
    bars = right.bar(range(3), [b/1e6 for b in heights], color=[BLUE, BLUE, ORANGE], width=.59)
    right.axhline(0, color='#222222', lw=.6)
    right.bar_label(bars, fmt='%+.1f', padding=1, fontsize=7)
    right.set_xticks(range(3), ['QMC', 'Copper', 'Other\n20'])
    right.set(ylim=(-26, 104), yticks=[0, 25, 50, 75, 100], title='External saving (MB)')
    return fig


def parallel_figure(phases, schedules):
    fig, (left, right) = panels()
    threads = list(phases)
    curves = [('API', 'api_ns', BLUE, 'o-'), ('Team', 'team_ns', GREEN, 's--'),
              ('Residual', 'residual_ns', ORANGE, '^:'), ('Pack', 'pack_ns', '#555555', 'x-.')]
    for label, field, color, fmt in curves:
        series = [phases[n][field]/1e6 for n in threads]
        left.plot(range(len(threads)), series, fmt, lw=.95, ms=3.1, color=color, label=label)
    left.set_yscale('log'); left.set_ylim(7, 1200)
    left.set_yticks([10,30,100,300,1000], ['10','30','100','300','1000'])
    left.minorticks_off(); left.set_xticks(range(5),threads)
    left.set(title='Encode time (ms)', xlabel='Threads')
    fig.legend(*left.get_legend_handles_labels(), loc='outside lower center', ncols=4,
               handlelength=1.4, handletextpad=.35, columnspacing=1.3, frameon=False)
    for x, stats in enumerate(schedules.values()):
        ratios = list(stats['paired'].values())
        # Fixed lateral offsets distinguish nearby observations, not different thread counts.
        right.scatter([x+(i-3)*.069 for i in range(7)],ratios,s=11,c=BLUE,linewidths=.3,
                      edgecolors='white',zorder=3)
    right.axhline(1,color='#222222',ls='--',lw=.7)
    right.set_xticks(range(3),[16,64,128]);right.set_yticks([1,1.5,2,2.5,3])
    right.set(xlim=(-.5,2.5), ylim=(.85,3.12), xlabel='Threads',title='Decode time ratio')
    right.text(.97,.94,'Dynamic-1\n/ guided-1',ha='right',va='top',transform=right.transAxes)
    return fig


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--preview',type=Path,help='Also render PNG previews in this directory')
    args = parser.parse_args()
    a1, a2, a3 = sizes()
    a4, a5, a6 = server()
    check(a1, a2, a3, a4, a5, a6)
    with plt.rc_context(STYLE):
        for name,fig in [('layout_sensitivity',layout_figure(a2, a3)),
                         ('parallel_diagnostics',parallel_figure(a5, a6))]:
            fig.savefig(ROOT/'paper/figures'/(name+'.pdf'), metadata={'CreationDate':None,'ModDate':None})
            if args.preview:
                args.preview.mkdir(parents=True, exist_ok=True)
                fig.savefig(args.preview/(name+'.png'),dpi=220)
            plt.close(fig)


if __name__ == '__main__':
    main()
