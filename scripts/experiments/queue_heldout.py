"""Submit the held-out campaign as Amarel job slots become available."""
import argparse
import json
import os
import subprocess
import time
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[2]
from datetime import date
os.environ.setdefault('WATERDIFFUSION_RUN_DATE', date.today().isoformat())
ROOT = PROJECT / 'runs' / os.environ['WATERDIFFUSION_RUN_DATE']
(PROJECT / 'runs/slurm_logs').mkdir(parents=True, exist_ok=True)
os.chdir(PROJECT)
RUN = 'scripts/experiments/run_heldout.sh'
BASE = ['sbatch', '--parsable', '--account=general', '--cpus-per-task=4', '--kill-on-invalid-dep=yes',
        f'--output={PROJECT}/runs/slurm_logs/heldout-%x-%A_%a.log']
GPU = ['--partition=gpu', '--constraint=ampere|adalovelace', '--exclude=gpuk004', '--gres=gpu:1', '--mem=32G']
PPL = ['--partition=gpu', '--constraint=adalovelace', '--exclude=gpuk004', '--gres=gpu:2', '--mem=48G']
CPU = ['--partition=main', '--mem=12G']


def campaign():
    jobs = []

    def add(name, resources, duration, args, dependencies=(), shards=None):
        options = resources + ['--time=' + duration]
        if shards:
            options += [f'--array=0-{shards-1}']
            args += ['--num-shards', str(shards)]
        jobs.append((name, options, args, dependencies))
        return name

    for steps in (300, 100):
        for temp in ('0', '0.5'):
            prefix = f'llada-{steps}-t{temp}'
            args = ['llada', str(steps), temp]
            cal = ()
            if steps == 100:
                cal = (add(prefix+'-cal', GPU, '03:00:00', args+['calibration', 'generate'], shards=10),)
            gen = add(prefix+'-test', GPU, '06:00:00', args+['test', 'generate'], shards=32)
            score = add(prefix+'-ppl', PPL, '06:00:00', args+['test', 'score'], (gen,))
            add(prefix+'-report', CPU, '00:30:00', args+['test', 'report'], (score,)+cal)
    download = add('dream-download', CPU, '04:00:00', ['download-dream'])
    for steps in (300, 100):
        for temp in ('0.5', '0'):
            prefix = f'dream-{steps}-t{temp}'
            args = ['dream', str(steps), temp]
            check = add(prefix+'-check', GPU, '00:45:00', args+['dev', 'check'], (download,))
            cal = add(prefix+'-cal', GPU, '05:00:00', args+['calibration', 'generate'], (check,), 16)
            dev = add(prefix+'-transfer', GPU, '08:00:00', args+['dev', 'generate'], (check,), 16)
            score = add(prefix+'-transfer-ppl', PPL, '04:00:00', args+['dev', 'score'], (dev,))
            plan = add(prefix+'-plan', CPU, '00:30:00', args+['dev', 'plan'], (cal, score))
            refine = add(prefix+'-refine', GPU, '08:00:00', args+['dev', 'refine'], (plan,), 16)
            refined = add(prefix+'-refine-ppl', PPL, '04:00:00', args+['dev', 'score-final'], (refine,))
            lock = add(prefix+'-lock', CPU, '00:30:00', args+['dev', 'select'], (refined,))
            test = add(prefix+'-test', GPU, '12:00:00', args+['test', 'generate'], (lock,), 32)
            test_score = add(prefix+'-test-ppl', PPL, '08:00:00', args+['test', 'score'], (test,))
            add(prefix+'-report', CPU, '00:30:00', args+['test', 'report'], (test_score,))
    return jobs


def save(path, state):
    temp = path.with_suffix('.tmp')
    temp.write_text(json.dumps(state, indent=2) + '\n')
    temp.replace(path)


def active_dependencies(ids):
    """Drop completed dependencies which may have aged out of Slurm's queue."""
    if not ids:
        return []
    query = subprocess.run(['sacct', '-X', '-n', '-P', '-j', ','.join(ids), '-o', 'JobID,State'],
                           text=True, capture_output=True, check=True)
    active = []
    for job in ids:
        states = [line.split('|')[1].split()[0] for line in query.stdout.splitlines()
                  if line.split('|')[0] == job or line.split('|')[0].startswith(job+'_')]
        if not states or any(state != 'COMPLETED' for state in states):
            active.append(job)
    return active


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--existing', nargs='*', default=[])
    args = parser.parse_args()
    state_path = ROOT / 'heldout/submissions.json'
    state_path.parent.mkdir(parents=True, exist_ok=True)
    state = json.loads(state_path.read_text()) if state_path.exists() else {}
    for entry in args.existing:
        name, job = entry.split('=', 1)
        if name in state and state[name] != job:
            raise ValueError(f'Different job already recorded for {name}')
        state[name] = job
    save(state_path, state)
    jobs = campaign()
    started = time.monotonic()
    while any(name not in state for name, *_ in jobs):
        progressed = False
        for name, resources, arguments, depends in jobs:
            if name in state or any(d not in state for d in depends):
                continue
            dependencies = active_dependencies([state[d] for d in depends])
            # Keep array slots available for jobs that can actually execute.
            # Small dependent jobs can still be registered ahead of time.
            if dependencies and any(option.startswith('--array=') for option in resources):
                continue
            if name.endswith('-refine') and not dependencies:
                _, steps, temperature = arguments[:3]
                plan = ROOT / 'heldout' / f'dream-{steps}-topk/dev/T{float(temperature):g}/transfer_plan.json'
                if plan.exists() and not json.loads(plan.read_text())['refine']:
                    state[name] = state[depends[0]]
                    state[name+'-ppl'] = state[depends[0]]
                    save(state_path, state)
                    print(f'{name}: transfer matched all three regions; refinement skipped', flush=True)
                    progressed = True
                    continue
            dep = ['--dependency=afterok:'+':'.join(dependencies)] if dependencies else []
            result = subprocess.run(BASE+resources+dep+['--job-name='+name, RUN]+arguments,
                                    text=True, capture_output=True)
            if result.returncode == 0:
                job = result.stdout.strip().split(';')[0]
                if not job.isdigit():
                    raise RuntimeError(f'Unexpected sbatch output: {result.stdout}')
                state[name] = job
                save(state_path, state)
                print(name, job, flush=True)
                progressed = True
            elif 'QOSMaxSubmitJobPerUserLimit' not in result.stderr:
                raise RuntimeError(f'{name}: {result.stderr}')
        if not progressed:
            print('Waiting for available submission slots or dependencies', flush=True)
            # Resume the persisted queue before the three-day walltime expires.
            if time.monotonic() - started > 60 * 3600 and os.environ.get('SLURM_JOB_ID'):
                subprocess.run(['scontrol', 'requeue', os.environ['SLURM_JOB_ID']], check=True)
                return
            time.sleep(60)
    print('All campaign jobs submitted.', flush=True)


if __name__ == '__main__':
    main()
