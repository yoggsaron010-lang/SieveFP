"""Validate and summarize the matched-layout timing kit output.

Usage:
  python3 -B report.py smoke     # validate smoke/ only
  python3 -B report.py out       # validate out/ and write report.md, CSVs and summary.json
All checks are offline; no benchmark is run here.
"""
import csv
import json
from pathlib import Path
import statistics
import sys

ROOT = Path(__file__).resolve().parent
METHODS = ('sf04', 'pco_matched')
HASH_FIELD = {'sf04': 'xxh64', 'bs64': 'xxh64', 'pco_matched': 'fnv1a64'}
LABEL = {
    'sf04': 'SieveFP (SF04)',
    'pco_matched': 'Indexed Pcodec L8 (matched tiles)',
    'bs64': '64 KiB BS + Zstd-3',
}


def fail(msg):
    raise ValueError(msg)


def validate_group_lines(group, lines, dataset, repeats):
    """Validate one raw JSONL group and return method -> {warmup, measured, comp, hash}."""
    name, nt = group['name'], group['threads']
    expected = len(METHODS) * (1 + repeats)
    if len(lines) != expected:
        fail(f'{name} t{nt}: expected {expected} records, found {len(lines)}')
    warm_order = group['warmup_order']
    round_orders = group['round_orders']
    if len(round_orders) != repeats:
        fail(f'{name} t{nt}: plan repeats mismatch')
    out = {}
    pos = 0
    for phase, round_no, order in [('warmup', -1, warm_order)] + [
        ('measured', r, round_orders[r]) for r in range(repeats)
    ]:
        if sorted(order) != sorted(METHODS):
            fail(f'{name} t{nt}: invalid method order in plan')
        for oi, method in enumerate(order):
            rec = lines[pos]
            pos += 1
            if rec.get('phase') != phase or rec.get('round') != round_no:
                fail(f'{name} t{nt}: phase/round mismatch at line {pos}')
            if rec.get('order_index') != oi or rec.get('order') != order:
                fail(f'{name} t{nt}: order mismatch at line {pos}')
            if rec.get('method') != method:
                fail(f'{name} t{nt}: method mismatch at line {pos}')
            if rec.get('dataset') != name or rec.get('threads') != nt:
                fail(f'{name} t{nt}: dataset/threads mismatch at line {pos}')
            if rec.get('raw') != dataset['bytes']:
                fail(f'{name} t{nt}: raw bytes mismatch at line {pos}')
            if rec.get('exact') is not True:
                fail(f'{name} t{nt}: exact flag is not true at line {pos}')
            if rec.get('warmup') is not (phase == 'warmup'):
                fail(f'{name} t{nt}: warmup flag mismatch at line {pos}')
            comp = rec.get('compressed')
            enc, dec = rec.get('enc_ns'), rec.get('dec_ns')
            if not isinstance(comp, int) or comp <= 0:
                fail(f'{name} t{nt}: bad compressed length at line {pos}')
            if not isinstance(enc, int) or enc <= 0 or not isinstance(dec, int) or dec <= 0:
                fail(f'{name} t{nt}: bad timing at line {pos}')
            hf = HASH_FIELD[method]
            if not isinstance(rec.get(hf), str) or not rec.get(hf):
                fail(f'{name} t{nt}: missing {hf} at line {pos}')
            item = out.setdefault(method, {'warmup': None, 'measured': [], 'comp': comp, 'hash': rec[hf]})
            if comp != item['comp'] or rec[hf] != item['hash']:
                fail(f'{name} t{nt} {method}: non-deterministic length or fingerprint')
            if phase == 'warmup':
                item['warmup'] = rec
            else:
                item['measured'].append(rec)
    for method in METHODS:
        if method not in out or len(out[method]['measured']) != repeats:
            fail(f'{name} t{nt}: missing {method} measurements')
    return out


def load_group_file(path):
    lines = []
    for ln in Path(path).read_text(encoding='utf8').splitlines():
        if ln.strip():
            lines.append(json.loads(ln))
    return lines


def plan_checks(plan):
    """Validate plan.json plan_results against frozen references where available."""
    problems = []
    for name, info in plan.get('plan_results', {}).items():
        ds = next((d for d in plan['inputs'] if d['name'] == name), None)
        if ds is None:
            problems.append(f'plan result for unknown dataset {name}')
            continue
        if info.get('bswap'):
            problems.append(f'{name}: SF04 requested byte reversal; the matched Pcodec worker only covers non-swapped inputs')
        if 'sf_bytes' in ds:
            if info.get('sf_shaped') != ds['sf_bytes']:
                problems.append(f"{name}: SF04 shaped length {info.get('sf_shaped')} != reference {ds['sf_bytes']}")
            if info.get('tiles') != ds.get('tiles'):
                problems.append(f"{name}: tile count {info.get('tiles')} != reference {ds.get('tiles')}")
            if info.get('demux') != ds.get('demux'):
                problems.append(f"{name}: demux flag {info.get('demux')} != reference {ds.get('demux')}")
            if info.get('bswap') != ds.get('bswap'):
                problems.append(f"{name}: bswap flag {info.get('bswap')} != reference {ds.get('bswap')}")
    return problems


def collect(folder):
    folder = Path(folder)
    plan = json.loads((folder / 'plan.json').read_text(encoding='utf8'))
    repeats = plan['repeats']
    smoke = plan['smoke']
    inputs = {d['name']: d for d in plan['inputs']}
    problems = plan_checks(plan)
    groups = {}
    for key, g in plan['groups'].items():
        dataset = inputs[g['name']]
        path = folder / 'raw' / (key + '.jsonl')
        if not path.is_file():
            problems.append(f'missing raw group file: {path.name}')
            continue
        try:
            lines = load_group_file(path)
            groups[key] = validate_group_lines(g, lines, dataset, repeats)
        except Exception as e:
            problems.append(str(e))
    seen = {}
    for key, g in plan['groups'].items():
        if key not in groups:
            continue
        for m in METHODS:
            frame = (groups[key][m]['comp'], groups[key][m]['hash'])
            prev = seen.setdefault((g['name'], m), (frame, g['threads']))
            if prev[0] != frame:
                problems.append(f"{g['name']} {m}: frame differs between thread counts {prev[1]} and {g['threads']}")
    if not smoke:
        for key, g in plan['groups'].items():
            if key not in groups:
                continue
            dataset = inputs[g['name']]
            if 'sf_bytes' in dataset:
                got = groups[key]['sf04']['comp']
                if got != dataset['sf_bytes']:
                    problems.append(f"{g['name']} t{g['threads']}: SF04 compressed {got} != reference {dataset['sf_bytes']}")
            if 'pco_bytes' in dataset:
                got = groups[key]['pco_matched']['comp']
                if got != dataset['pco_bytes']:
                    problems.append(f"{g['name']} t{g['threads']}: PCO compressed {got} != reference {dataset['pco_bytes']}")
    return plan, groups, problems


def summarize(folder, write=True):
    folder = Path(folder)
    plan, groups, problems = collect(folder)
    if problems:
        raise ValueError('validation failed:\n  ' + '\n  '.join(problems))
    repeats = plan['repeats']
    threads = plan['threads']
    inputs = {d['name']: d for d in plan['inputs']}
    method_of = {}
    for key, g in plan['groups'].items():
        name, nt = g['name'], g['threads']
        for m in METHODS:
            recs = groups[key][m]['measured']
            enc = [r['enc_ns'] for r in recs]
            dec = [r['dec_ns'] for r in recs]
            comp = groups[key][m]['comp']
            raw = inputs[name]['bytes']
            method_of[(name, nt, m)] = dict(
                raw_bytes=raw, comp_bytes=comp, cr=raw / comp,
                enc_median_ns=statistics.median(enc), dec_median_ns=statistics.median(dec),
                enc_min_ns=min(enc), enc_max_ns=max(enc),
                dec_min_ns=min(dec), dec_max_ns=max(dec),
                enc_GBps=raw / 1e9 / (statistics.median(enc) / 1e9),
                dec_GBps=raw / 1e9 / (statistics.median(dec) / 1e9),
                hash=groups[key][m]['hash'], rounds=repeats,
            )

    datasets = plan['dataset_order']
    per_threads = {}
    for nt in threads:
        methods = {}
        for m in METHODS:
            per_ds = {}
            for name in datasets:
                per_ds[name] = method_of[(name, nt, m)]
            total_raw = sum(inputs[n]['bytes'] for n in datasets)
            total_comp = sum(per_ds[n]['comp_bytes'] for n in datasets)
            enc_sum_ns = sum(per_ds[n]['enc_median_ns'] for n in datasets)
            dec_sum_ns = sum(per_ds[n]['dec_median_ns'] for n in datasets)
            methods[m] = dict(
                total_bytes=total_comp,
                agg_cr=total_raw / total_comp,
                batch_enc_GBps=total_raw / 1e9 / (enc_sum_ns / 1e9),
                batch_dec_GBps=total_raw / 1e9 / (dec_sum_ns / 1e9),
                median_dataset_enc_GBps=statistics.median(per_ds[n]['enc_GBps'] for n in datasets),
                median_dataset_dec_GBps=statistics.median(per_ds[n]['dec_GBps'] for n in datasets),
                per_dataset=per_ds,
            )
        t = dict(methods=methods)
        if all('sf_bytes' in inputs[n] for n in datasets):
            sf_bytes = sum(inputs[n]['sf_bytes'] for n in datasets)
            pco_bytes = sum(inputs[n]['pco_bytes'] for n in datasets)
            t['size_reference'] = dict(
                sf04_total_bytes=sf_bytes, pco_matched_total_bytes=pco_bytes,
                sf04_saved_pct_vs_pco=100.0 * (pco_bytes - sf_bytes) / pco_bytes,
            )
            if 'bs64' in methods:
                t['size_reference']['sf04_saved_pct_vs_bs'] = (
                    100.0 * (methods['bs64']['total_bytes'] - sf_bytes) / methods['bs64']['total_bytes'])
        t['speed_ratios'] = dict(
            sf04_vs_pco_enc=methods['sf04']['batch_enc_GBps'] / methods['pco_matched']['batch_enc_GBps'],
            sf04_vs_pco_dec=methods['sf04']['batch_dec_GBps'] / methods['pco_matched']['batch_dec_GBps'],
        )
        if 'bs64' in methods:
            t['speed_ratios'].update(
                sf04_vs_bs_enc=methods['sf04']['batch_enc_GBps'] / methods['bs64']['batch_enc_GBps'],
                sf04_vs_bs_dec=methods['sf04']['batch_dec_GBps'] / methods['bs64']['batch_dec_GBps'])
        per_threads[str(nt)] = t

    summary = dict(
        smoke=plan['smoke'], seed=plan['seed'], repeats=repeats, threads=threads,
        methods=list(METHODS),
        total_raw_bytes=sum(inputs[n]['bytes'] for n in datasets),
        n_datasets=len(datasets), datasets=datasets,
        validation=dict(exact_records=sum(
            len(METHODS) * (1 + repeats) for _ in plan['groups']), groups=len(plan['groups']),
            deterministic=True, reference_sizes_matched=not plan['smoke'],
            problems=[]),
        per_threads=per_threads,
    )
    if write:
        (folder / 'summary.json').write_text(json.dumps(summary, indent=2) + '\n', encoding='utf8')
        with (folder / 'medians.csv').open('w', newline='', encoding='utf8') as f:
            w = csv.writer(f)
            w.writerow(['dataset', 'threads', 'method', 'raw_bytes', 'comp_bytes', 'cr',
                        'enc_median_ns', 'dec_median_ns', 'enc_min_ns', 'enc_max_ns',
                        'dec_min_ns', 'dec_max_ns', 'enc_GBps', 'dec_GBps', 'hash'])
            for nt in threads:
                for name in datasets:
                    for m in METHODS:
                        r = method_of[(name, nt, m)]
                        w.writerow([name, nt, m, r['raw_bytes'], r['comp_bytes'], f"{r['cr']:.6f}",
                                    f"{r['enc_median_ns']:.0f}", f"{r['dec_median_ns']:.0f}",
                                    r['enc_min_ns'], r['enc_max_ns'], r['dec_min_ns'], r['dec_max_ns'],
                                    f"{r['enc_GBps']:.6f}", f"{r['dec_GBps']:.6f}", r['hash']])
        with (folder / 'rounds.csv').open('w', newline='', encoding='utf8') as f:
            w = csv.writer(f)
            w.writerow(['dataset', 'threads', 'method', 'round', 'order_index', 'compressed',
                        'enc_ns', 'dec_ns', 'enc_GBps', 'dec_GBps'])
            for nt in threads:
                for name in datasets:
                    for m in METHODS:
                        key = f'{name}__t{nt}'
                        raw = inputs[name]['bytes']
                        for rec in groups[key][m]['measured']:
                            w.writerow([name, nt, m, rec['round'], rec['order_index'], rec['compressed'],
                                        rec['enc_ns'], rec['dec_ns'],
                                        f"{raw / rec['enc_ns']:.6f}", f"{raw / rec['dec_ns']:.6f}"])
        write_markdown(folder, plan, summary, groups, inputs, datasets, per_threads, method_of)
    return summary


def write_markdown(folder, plan, summary, groups, inputs, datasets, per_threads, method_of):
    L = []
    L.append('# SieveFP matched-layout timing report\n')
    mode = 'smoke' if plan['smoke'] else 'full'
    L.append(f'- Mode: **{mode}**')
    L.append(f"- Seed: `{plan['seed']}`; warm-up: 1 full encode/decode per method (excluded); "
             f"measured repeats: **{plan['repeats']}**, method order randomly shuffled within every round and dataset x thread group.")
    L.append(f"- Datasets: {len(datasets)}; total raw bytes: {summary['total_raw_bytes']:,}.")
    L.append('- Methods: `sf04` = SieveFP v3.1.1/SF04 (dims supplied, OpenMP); '
             '`pco_matched` = indexed Pcodec 1.1.0 L8 on the identical SF04 tile plan '
             '(timed encode includes tile gather, per-tile standalone streams, 24+8T directory and frame assembly; '
             'timed decode includes directory parsing, decoding and scatter).')
    L.append('- Validation: all records `exact=true`; compressed lengths and fingerprints identical across '
             'warm-up, repeats and thread counts; reference SF04/PCO lengths matched'
             + ('' if not plan['smoke'] else ' (smoke uses truncated arrays; no size reference checks)') + '.\n')
    L.append('## Aggregate by thread count\n')
    L.append('| Threads | Method | Compressed bytes | AggCR | Batch enc (GB/s) | Batch dec (GB/s) | Median-dataset enc (GB/s) | Median-dataset dec (GB/s) |')
    L.append('|---:|---|---:|---:|---:|---:|---:|---:|')
    for nt in plan['threads']:
        t = per_threads[str(nt)]
        for m in METHODS:
            x = t['methods'][m]
            L.append(f"| {nt} | {LABEL[m]} | {x['total_bytes']:,} | {x['agg_cr']:.4f} | "
                     f"{x['batch_enc_GBps']:.3f} | {x['batch_dec_GBps']:.3f} | "
                     f"{x['median_dataset_enc_GBps']:.3f} | {x['median_dataset_dec_GBps']:.3f} |")
    L.append('')
    if not plan['smoke']:
        L.append('Batch rates use total raw bytes divided by the sum of per-dataset median times; '
                 'median-dataset rates take the median of per-dataset rates.\n')
        L.append('## Paired ratios (SieveFP vs matched Pcodec L8)\n')
        L.append('| Threads | SF04 total bytes saved vs PCO | SF04 encode speed / PCO | SF04 decode speed / PCO |')
        L.append('|---:|---:|---:|---:|')
        for nt in plan['threads']:
            t = per_threads[str(nt)]
            L.append(f"| {nt} | {t['size_reference']['sf04_saved_pct_vs_pco']:.2f}% | "
                     f"{t['speed_ratios']['sf04_vs_pco_enc']:.3f}x | {t['speed_ratios']['sf04_vs_pco_dec']:.3f}x |")
        L.append('')
        if 'bs64' in per_threads[str(plan['threads'][0])]['methods']:
            L.append('| Threads | SF04 total bytes saved vs 64 KiB BS | SF04 encode speed / BS | SF04 decode speed / BS |')
            L.append('|---:|---:|---:|---:|')
            for nt in plan['threads']:
                t = per_threads[str(nt)]
                L.append(f"| {nt} | {t['size_reference']['sf04_saved_pct_vs_bs']:.2f}% | "
                         f"{t['speed_ratios']['sf04_vs_bs_enc']:.3f}x | {t['speed_ratios']['sf04_vs_bs_dec']:.3f}x |")
            L.append('')
    for nt in plan['threads']:
        L.append(f'## Per-dataset detail, {nt} thread(s)\n')
        cols = ['Dataset']
        for m in METHODS:
            cols += [f'{LABEL[m]} MB', f'{LABEL[m]} enc', f'{LABEL[m]} dec']
        L.append('| ' + ' | '.join(cols) + ' |')
        L.append('|---|' + '---:|' * (len(cols) - 1))
        t = per_threads[str(nt)]['methods']
        for name in datasets:
            row = [name]
            for m in METHODS:
                x = t[m]['per_dataset'][name]
                row += [f"{x['comp_bytes'] / 1e6:.3f}", f"{x['enc_GBps']:.3f}", f"{x['dec_GBps']:.3f}"]
            L.append('| ' + ' | '.join(row) + ' |')
        L.append('')
        L.append('Throughputs are decimal GB/s; MB is 10^6 bytes. Values are medians of the measured rounds.\n')
    (Path(folder) / 'report.md').write_text('\n'.join(L), encoding='utf8')


def smoke(folder=None):
    folder = Path(folder or (ROOT / 'smoke'))
    s = summarize(folder, write=True)
    plan = json.loads((folder / 'plan.json').read_text(encoding='utf8'))
    expected_groups = len(plan['groups'])
    expected_records = len(METHODS) * (1 + plan['repeats']) * expected_groups
    if s['validation']['exact_records'] != expected_records:
        raise ValueError('smoke record count mismatch')
    print(f"SMOKE PASS: {expected_groups} groups, {expected_records} records, all exact, deterministic, "
          f"{len(plan['inputs'])} truncated inputs")
    return s


def main():
    if len(sys.argv) != 2 or sys.argv[1] not in ('smoke', 'out'):
        print('usage: python3 -B report.py {smoke|out}', file=sys.stderr)
        return 2
    if sys.argv[1] == 'smoke':
        smoke(ROOT / 'smoke')
        return 0
    s = summarize(ROOT / 'out', write=True)
    print(f"PASS: {s['validation']['groups']} groups, {s['validation']['exact_records']} records, "
          f"reference sizes matched, report written to out/report.md")
    return 0


if __name__ == '__main__':
    try:
        sys.exit(main())
    except Exception as e:
        print('FAIL:', e, file=sys.stderr)
        sys.exit(1)
