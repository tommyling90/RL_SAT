"""Shared result logging for training and fixed-policy evaluation (stdlib only)."""
import csv
import hashlib
import json
import platform
import subprocess
import sys
import threading
import time
from datetime import datetime, timezone
from pathlib import Path

FIELDS = ['episode', 'epoch', 'mode', 'training_seed', 'agent_seed', 'solver_seed',
          'instance', 'instance_sha256', 'status', 'returncode', 'conflicts',
          'decisions', 'propagations', 'total_reward', 'terminal_reward',
          'has_terminal_reward', 'first_uip', 'last_uip', 'all_uip', 'all_uip_removed',
          'solve_wall_seconds',
          'solve_cpu_seconds', 'process_wall_seconds', 'table', 'table_sha256',
          'trace', 'stdout', 'stderr']

_CSV_LOCK = threading.Lock()  # run_episode may be called from several threads.


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def instances(directory):
    files = sorted(p.resolve() for p in Path(directory).rglob('*')
                   if p.is_file() and p.name.endswith(('.cnf', '.cnf.gz')))
    if not files:
        raise ValueError(f'No CNFs found in {directory}')
    hashes = [sha256(p) for p in files]
    if len(set(hashes)) != len(hashes):
        raise ValueError('Exact duplicate CNF files found; remove duplicates before running')
    return files


def prepare(out, config, files, solver, tables=()):
    out = Path(out).resolve()
    out.mkdir(parents=True, exist_ok=False)  # Never overwrite an experiment.
    (out / 'logs').mkdir()
    (out / 'traces').mkdir()
    try:
        revision = subprocess.check_output(
            ['git', 'rev-parse', 'HEAD'], stderr=subprocess.DEVNULL, text=True).strip()
        dirty = bool(subprocess.check_output(
            ['git', 'status', '--porcelain'], stderr=subprocess.DEVNULL, text=True).strip())
    except (OSError, subprocess.CalledProcessError):
        revision, dirty = None, None
    manifest = {
        'created_utc': datetime.now(timezone.utc).isoformat(),
        'config': config, 'python': sys.version, 'platform': platform.platform(),
        'git_commit': revision, 'git_dirty': dirty,
        'solver': str(solver), 'solver_sha256': sha256(solver),
        'instances': [{'path': str(p), 'sha256': sha256(p)} for p in files],
        'tables': [{'path': str(p), 'sha256': sha256(p)} for p in tables],
    }
    (out / 'config.json').write_text(json.dumps(manifest, indent=2))
    with (out / 'episodes.csv').open('w', newline='') as f:
        csv.DictWriter(f, fieldnames=FIELDS).writeheader()
    return out


def run_episode(solver, instance, options, out, episode, epoch, mode,
                training_seed, agent_seed, solver_seed, trace=False, table=None):
    name = f'{episode:06d}'
    trace_path = out / 'traces' / f'{name}.csv'
    command = [str(solver), '-verb=0', f'-rnd-seed={solver_seed}', *options]
    if trace:
        command.append(f'-trace-file={trace_path}')
    command.append(str(instance))
    (out / 'logs' / f'{name}.command.json').write_text(json.dumps(command, indent=2))
    stdout = out / 'logs' / f'{name}.stdout.txt'
    stderr = out / 'logs' / f'{name}.stderr.txt'
    start = time.perf_counter()
    with stdout.open('w') as so, stderr.open('w') as se:
        result = subprocess.run(command, stdout=so, stderr=se)
    elapsed = time.perf_counter() - start
    summaries = [line[len('c EXPERIMENT '):] for line in stdout.read_text().splitlines()
                 if line.startswith('c EXPERIMENT ')]
    expected = {10: 'SAT', 20: 'UNSAT', 0: 'INDETERMINATE'}
    if result.returncode not in expected or len(summaries) != 1:
        raise RuntimeError(f'Invalid solver result; inspect {stdout} and {stderr}')
    summary = json.loads(summaries[0])
    if summary['status'] != expected[result.returncode]:
        raise RuntimeError(f'Status/exit-code mismatch: {stdout}')
    # Baselines have no RL rewards. No cut chosen => terminal reward is undefined.
    if not summary.pop('rl_enabled'):
        summary['total_reward'] = None
    if not summary['has_terminal_reward']:
        summary['terminal_reward'] = None
    row = dict(episode=episode, epoch=epoch, mode=mode,
               training_seed=training_seed, agent_seed=agent_seed, solver_seed=solver_seed,
               instance=str(instance), instance_sha256=sha256(instance),
               returncode=result.returncode, process_wall_seconds=elapsed,
               table=str(table) if table else '',
               table_sha256=sha256(table) if table else '',
               trace=str(trace_path) if trace else '', stdout=str(stdout), stderr=str(stderr),
               **summary)
    with _CSV_LOCK, (out / 'episodes.csv').open('a', newline='') as f:
        csv.DictWriter(f, fieldnames=FIELDS).writerow(row)
    return row


def snapshot_table(table, out, episode):
    lines = Path(table).read_text().splitlines()
    header = lines[0].split()
    if (len(header) != 3 or header[:2] != ['RL_SAT_QTABLE_V1', '4']
            or header[2] not in ('2', '3') or len(lines) != 1 + 4 * int(header[2])):
        raise ValueError('Unexpected Q-table format')
    actions = int(header[2])
    dest = out / 'qvalues.csv'
    exists = dest.exists()
    with dest.open('a', newline='') as f:
        writer = csv.writer(f)
        if not exists:
            writer.writerow(['episode', 'state', 'action', 'q_value', 'updates'])
        for i, line in enumerate(lines[1:]):
            q, updates = line.split()
            writer.writerow([episode, i // actions, i % actions, q, updates])
