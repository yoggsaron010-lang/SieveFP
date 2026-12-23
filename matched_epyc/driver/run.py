"""Run the matched-layout timing protocol on the seven EPYC arrays.

Each dataset x thread-count group starts persistent workers (SieveFP, matched
Pcodec L8, 64 KiB BS), performs one warm-up pass of every method in random
order, then runs a fixed number of measured rounds in which method order is
independently shuffled. Every record is checked by bitwise round-trip before it
is written. Output is durable per group; completed groups are skipped on resume
when the same plan.json and raw records validate.
"""
import argparse
import datetime as dt
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import random
import shutil
import subprocess
import sys
import time

from report import METHODS, load_group_file, validate_group_lines

ROOT = Path(__file__).resolve().parent
BIN = ROOT / 'bin'
EXE = '.exe' if os.name == 'nt' else ''
SEED = 20261216
ENV = {
    'OMP_DYNAMIC': 'FALSE',
    'OMP_PLACES': 'cores',
    'OMP_PROC_BIND': 'close',
    'OMP_MAX_ACTIVE_LEVELS': '1',
    'OMP_WAIT_POLICY': 'PASSIVE',
    'LC_ALL': 'C',
}
SMOKE_SAMPLES = [
    ('wave_f32', [32, 128, 256]),
    ('nyc_taxi2015_f64', [65539, 7]),
    ('blind3_sci_copper_d2x_f32', [19, 16385]),
]


def utc():
    return dt.datetime.now(dt.timezone.utc).isoformat()


def digest(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for b in iter(lambda: f.read(2 ** 20), b''):
            h.update(b)
    return h.hexdigest()


def integrity():
    man = json.loads((ROOT / 'manifest.json').read_text(encoding='utf8'))
    for k, h in man['files'].items():
        p = ROOT / k
        if not p.is_file() or digest(p) != h:
            raise ValueError('modified input: ' + k)
    return man


def seeded_rng(*parts):
    payload = ':'.join(str(p) for p in (SEED,) + parts).encode('utf8')
    h = hashlib.sha256(payload).digest()
    return random.Random(int.from_bytes(h[:8], 'little'))


def datasets(smoke, data_archive, root):
    rows = json.loads((ROOT / 'inputs.json').read_text(encoding='utf8'))
    if not smoke:
        if digest(data_archive) != integrity()['data_sha256']:
            raise ValueError('array archive SHA-256')
        for d in rows:
            p = root / d['path']
            if not p.is_file() or p.stat().st_size != d['bytes'] or digest(p) != d['sha256']:
                raise ValueError('input missing or changed: ' + d['name'])
        return rows
    samples = []
    inp = ROOT / 'smoke_inputs'
    inp.mkdir(exist_ok=True)
    for name, dims in SMOKE_SAMPLES:
        src = next(d for d in rows if d['name'] == name)
        n = math.prod(dims) * int(src['dtype'][1:]) // 8
        with open(root / src['path'], 'rb') as f:
            prefix = f.read(n)
        if len(prefix) != n:
            raise ValueError('short smoke sample: ' + name)
        target = inp / (name + '.bin')
        if not target.is_file() or target.read_bytes() != prefix:
            target.write_bytes(prefix)
        samples.append(dict(name=name, dtype=src['dtype'], dims=dims, bytes=n,
                            path='smoke_inputs/' + name + '.bin',
                            sha256=hashlib.sha256(prefix).hexdigest()))
    return samples


def host():
    meta = dict(
        os=platform.system(), release=platform.release(), machine=platform.machine(),
        python=sys.version, environment=ENV,
        build=json.loads((BIN / 'build.json').read_text(encoding='utf8')),
    )
    if os.name != 'nt':
        meta['cpus'] = sorted(os.sched_getaffinity(0))
        meta['lscpu'] = subprocess.check_output(['lscpu'], text=True, env=dict(os.environ, LC_ALL='C'))
        for f in ('cpu.max', 'memory.max', 'cpuset.cpus.effective'):
            p = Path('/sys/fs/cgroup') / f
            if p.is_file():
                meta[f] = p.read_text().strip()
        meta['boot_id'] = digest('/proc/sys/kernel/random/boot_id')
        meta['available_kib'] = int(next(
            line for line in Path('/proc/meminfo').read_text().splitlines()
            if line.startswith('MemAvailable:')).split()[1])
    else:
        meta['cpus'] = list(range(os.cpu_count() or 1))
    for name, h in meta['build']['binary'].items():
        if digest(BIN / (name + EXE)) != h:
            raise ValueError('binary mismatch: ' + name)
    if meta['build']['manifest'] != digest(ROOT / 'manifest.json'):
        raise ValueError('stale build; manifest changed')
    return meta


def guard(meta, smoke, max_threads):
    if smoke:
        return
    if os.name == 'nt':
        raise RuntimeError('full run requires Linux')
    if len(meta['cpus']) < max_threads:
        raise RuntimeError(f'full run needs at least {max_threads} allowed Linux CPUs, found {len(meta["cpus"])}')
    count, period = meta.get('cpu.max', 'max 1').split()
    if count != 'max' and int(count) < max_threads * int(period):
        raise RuntimeError(f'cgroup CPU budget below {max_threads} CPUs')
    cap = meta.get('memory.max', 'max')
    if cap != 'max' and int(cap) < 12 * 2 ** 30:
        raise RuntimeError('memory limit below 12 GiB')
    if meta['available_kib'] < 12 * 1024 * 1024:
        raise RuntimeError('less than 12 GiB available memory')
    if shutil.disk_usage(ROOT).free < 2 * 2 ** 30:
        raise RuntimeError('less than 2 GiB free disk')


class Worker:
    def __init__(self, method, args, err_path, env, expected_raw):
        self.method = method
        self.err_path = Path(err_path)
        self.err_fh = self.err_path.open('wb')
        self.proc = subprocess.Popen(
            args, cwd=ROOT, env=env, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
            stderr=self.err_fh, text=True, encoding='utf8', bufsize=1)
        line = self.proc.stdout.readline()
        if not line:
            rc = self.proc.wait(timeout=10)
            tail = self.err_path.read_text(encoding='utf8', errors='replace')[-2000:]
            raise RuntimeError(f'{method} failed to start (rc={rc}): {tail}')
        ready = json.loads(line)
        if not ready.get('ready') or ready.get('method') != method:
            raise RuntimeError(f'{method}: bad ready line: {line!r}')
        if ready.get('raw') != expected_raw:
            raise RuntimeError(f'{method}: ready raw bytes {ready.get("raw")} != {expected_raw}')
        self.ready = ready

    def call(self, command):
        try:
            self.proc.stdin.write(command + '\n')
            self.proc.stdin.flush()
        except BrokenPipeError:
            pass
        line = self.proc.stdout.readline()
        if not line:
            rc = self.proc.wait(timeout=10)
            tail = self.err_path.read_text(encoding='utf8', errors='replace')[-2000:]
            raise RuntimeError(f'{self.method} {command} failed (rc={rc}): {tail}')
        rec = json.loads(line)
        if rec.get('method') != self.method:
            raise RuntimeError(f'{self.method}: unexpected reply {line!r}')
        return rec

    def close(self):
        rc = None
        try:
            if self.proc.poll() is None:
                try:
                    self.proc.stdin.write('quit\n')
                    self.proc.stdin.flush()
                    rc = self.proc.wait(timeout=60)
                except Exception:
                    self.proc.kill()
                    rc = self.proc.wait(timeout=10)
        finally:
            try:
                if self.proc.stdin:
                    self.proc.stdin.close()
            except Exception:
                pass
            try:
                if self.proc.stdout:
                    self.proc.stdout.close()
            except Exception:
                pass
            self.err_fh.close()
        if rc not in (0, None):
            tail = self.err_path.read_text(encoding='utf8', errors='replace')[-2000:]
            raise RuntimeError(f'{self.method} exited with {rc}: {tail}')


def make_plan(dataset, folder, force=False):
    plan_dir = folder / 'plans'
    plan_dir.mkdir(exist_ok=True, parents=True)
    plan_file = plan_dir / (dataset['name'] + '.plan')
    meta_file = plan_dir / (dataset['name'] + '.json')
    if not force and plan_file.is_file() and meta_file.is_file():
        info = json.loads(meta_file.read_text(encoding='utf8'))
        if info.get('plan_sha256') == digest(plan_file):
            check_plan_info(dataset, info)
            return info, plan_file
    cmd = [str(BIN / ('plan' + EXE)), dataset['path'], dataset['dtype'], *map(str, dataset['dims'])]
    print(utc(), 'plan', dataset['name'], flush=True)
    proc = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True, timeout=1800)
    if proc.returncode:
        raise RuntimeError(f"plan {dataset['name']} failed rc={proc.returncode}: {proc.stderr[-2000:]}")
    lines = proc.stdout.splitlines()
    if len(lines) < 3:
        raise RuntimeError(f"plan {dataset['name']} returned too few lines")
    info = json.loads(lines[0])
    plan_text = '\n'.join(lines[1:]) + '\n'
    info['tiles'] = len(lines) - 2
    plan_file.write_text(plan_text, encoding='utf8', newline='\n')
    info['plan_sha256'] = digest(plan_file)
    check_plan_info(dataset, info)
    meta_file.write_text(json.dumps(info, indent=2) + '\n', encoding='utf8')
    return info, plan_file


def check_plan_info(dataset, info):
    if info.get('bswap'):
        raise RuntimeError(f"{dataset['name']}: SF04 selected byte reversal; Pcodec worker covers non-swapped inputs only")
    if 'sf_bytes' in dataset:
        if info.get('sf_shaped') != dataset['sf_bytes']:
            raise RuntimeError(f"{dataset['name']}: sf_shaped {info.get('sf_shaped')} != reference {dataset['sf_bytes']}")
        if info.get('tiles') != dataset['tiles']:
            raise RuntimeError(f"{dataset['name']}: tiles {info.get('tiles')} != reference {dataset['tiles']}")
        if info.get('demux') != dataset['demux']:
            raise RuntimeError(f"{dataset['name']}: demux {info.get('demux')} != reference {dataset['demux']}")
        if info.get('bswap') != dataset['bswap']:
            raise RuntimeError(f"{dataset['name']}: bswap {info.get('bswap')} != reference {dataset['bswap']}")


def build_plan_meta(rows, threads, repeats, smoke):
    names = [d['name'] for d in rows]
    ds_order = list(names)
    if not smoke:
        seeded_rng('datasets').shuffle(ds_order)
    groups = {}
    group_order = []
    for name in names:
        torder = list(threads)
        seeded_rng('threads', name).shuffle(torder)
        for nt in torder:
            key = f'{name}__t{nt}'
            warm = seeded_rng('warmup', name, nt).sample(list(METHODS), len(METHODS))
            rounds = [seeded_rng('round', name, nt, r).sample(list(METHODS), len(METHODS))
                      for r in range(repeats)]
            groups[key] = dict(name=name, threads=nt, warmup_order=warm, round_orders=rounds)
            group_order.append(key)
    return ds_order, groups, group_order


def worker_command(method, dataset, nt, plan_file):
    if method == 'pco_matched':
        return [str(BIN / ('pco_matched_bench' + EXE)), dataset['path'], dataset['dtype'],
                str(nt), str(plan_file.resolve())]
    return [str(BIN / (method + EXE)), str(nt), dataset['path'], dataset['dtype'],
            *map(str, dataset['dims'])]


def record_line(rec, phase, round_no, oi, order, dataset, nt):
    out = dict(rec)
    out.update(dict(phase=phase, round=round_no, order_index=oi, order=list(order),
                    dataset=dataset['name'], threads=nt))
    return out


def run_group(folder, key, group, dataset, repeats, plan_files):
    name, nt = group['name'], group['threads']
    raw_dir = folder / 'raw'
    log_dir = folder / 'logs'
    raw_dir.mkdir(exist_ok=True, parents=True)
    log_dir.mkdir(exist_ok=True, parents=True)
    out_path = raw_dir / (key + '.jsonl')
    env = dict(os.environ, **ENV, OMP_NUM_THREADS=str(nt))
    workers = {}
    print(utc(), 'group', key, 'start', flush=True)
    t0 = time.monotonic()
    try:
        for m in METHODS:
            args = worker_command(m, dataset, nt, plan_files[name])
            workers[m] = Worker(m, args, log_dir / f'{key}__{m}.log', env, dataset['bytes'])
        with out_path.open('w', encoding='utf8', newline='\n') as out:
            def write(rec):
                out.write(json.dumps(rec, separators=(',', ':')) + '\n')
                out.flush()
                os.fsync(out.fileno())
            for oi, m in enumerate(group['warmup_order']):
                rec = workers[m].call('warmup')
                write(record_line(rec, 'warmup', -1, oi, group['warmup_order'], dataset, nt))
            for r, order in enumerate(group['round_orders']):
                for oi, m in enumerate(order):
                    rec = workers[m].call('run')
                    write(record_line(rec, 'measured', r, oi, order, dataset, nt))
        for w in workers.values():
            w.close()
        workers = {}
        # validate immediately against the planned structure
        lines = load_group_file(out_path)
        validate_group_lines(group, lines, dataset, repeats)
    finally:
        for w in workers.values():
            try:
                w.close()
            except Exception:
                pass
    print(utc(), 'group', key, 'done', f'{time.monotonic() - t0:.1f}s', flush=True)


def run(args):
    if args.smoke:
        repeats = args.repeats if args.repeats is not None else 1
        threads = [int(x) for x in (args.threads or '1,2').split(',')]
    else:
        repeats = args.repeats if args.repeats is not None else 7
        threads = [int(x) for x in (args.threads or '1,16,64').split(',')]
        if sorted(threads) != [1, 16, 64]:
            raise ValueError('full run threads must be 1,16,64')
        if not (5 <= repeats <= 7):
            raise ValueError('full run repeats must be between 5 and 7')
    if len(set(threads)) != len(threads) or min(threads) < 1:
        raise ValueError('invalid thread list')
    integrity()
    build = json.loads((BIN / 'build.json').read_text(encoding='utf8'))
    if build['manifest'] != digest(ROOT / 'manifest.json'):
        raise ValueError('stale build; rerun compile.py')
    meta = host()
    guard(meta, args.smoke, max(threads))
    data_archive = ROOT.parent / 'tpds_7datasets.tar.zst'
    rows = datasets(args.smoke, data_archive, ROOT)
    folder = ROOT / ('smoke' if args.smoke else 'out')
    folder.mkdir(exist_ok=True, parents=True)

    plan_results = {}
    plan_files = {}
    for d in rows:
        info, pf = make_plan(d, folder)
        plan_results[d['name']] = info
        plan_files[d['name']] = pf

    ds_order, groups, group_order = build_plan_meta(rows, threads, repeats, args.smoke)
    metadata = dict(
        smoke=bool(args.smoke), seed=SEED, repeats=repeats, threads=threads, methods=list(METHODS),
        inputs=rows, dataset_order=ds_order, groups=groups, plan_results=plan_results, host=meta,
    )
    plan_path = folder / 'plan.json'
    if plan_path.exists():
        recorded = json.loads(plan_path.read_text(encoding='utf8'))
        def clean(x):
            y = json.loads(json.dumps(x))
            for k in ('lscpu', 'available_kib'):
                y.get('host', {}).pop(k, None)
            return y
        if clean(recorded) != clean(metadata):
            raise RuntimeError('plan, source, boot or executable changed; use a fresh directory')
    else:
        plan_path.write_text(json.dumps(metadata, indent=2) + '\n', encoding='utf8')

    for key in group_order:
        g = groups[key]
        dataset = next(d for d in rows if d['name'] == g['name'])
        raw_path = folder / 'raw' / (key + '.jsonl')
        if raw_path.is_file():
            try:
                lines = load_group_file(raw_path)
                validate_group_lines(g, lines, dataset, repeats)
                print(utc(), 'group', key, 'already complete; skipping', flush=True)
                continue
            except Exception:
                print(utc(), 'group', key, 'incomplete; rerunning', flush=True)
        run_group(folder, key, g, dataset, repeats, plan_files)
    print('DONE', len(group_order), 'groups; now run report.py')


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--smoke', action='store_true')
    ap.add_argument('--repeats', type=int, default=None)
    ap.add_argument('--threads', default=None)
    args = ap.parse_args()
    try:
        run(args)
    except Exception as e:
        print('FAIL:', e, file=sys.stderr)
        sys.exit(1)
