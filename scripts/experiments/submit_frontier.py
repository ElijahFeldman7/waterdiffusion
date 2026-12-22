"""Submit one bounded, resumable Slurm pipeline per temperature."""
import argparse
import json
import subprocess
from pathlib import Path

import os
import shlex

PROJECT = Path(__file__).resolve().parents[2]
from datetime import date
os.environ.setdefault('WATERDIFFUSION_RUN_DATE', date.today().isoformat())
ROOT = PROJECT / 'runs' / os.environ['WATERDIFFUSION_RUN_DATE']
LOGS = PROJECT / 'runs/slurm_logs'
GPU = shlex.split(os.getenv('FRONTIER_GPU','--partition=gpu --constraint=ampere|adalovelace --exclude=gpuk004,gpuk018 --gres=gpu:1 --mem=32G'))
PPL = shlex.split(os.getenv('FRONTIER_PPL','--partition=gpu --constraint=adalovelace --exclude=gpuk004,gpuk018 --gres=gpu:2 --mem=48G'))
CPU = shlex.split(os.getenv('FRONTIER_CPU','--partition=main --mem=16G'))


def save(path, data):
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(data, indent=2)+'\n')
    tmp.replace(path)

RUN = 'scripts/experiments/run_frontier.sh'
CONDITIONS = ['llada-300','dream-300','llada-100','dream-100']
# Each worker handles its strided logical shards sequentially across conditions.
STAGES = {
    'calibrate': (GPU,16,True), 'grid': (GPU,60,True), 'grid-score': (PPL,16,False),
    'plan': (CPU,1,False), 'refine': (GPU,48,True), 'lock': (PPL,12,False),
    'test': (GPU,60,True), 'report': (PPL,16,False),
    'bench': (GPU,12,True), 'variance': (GPU,10,True), 'diagnostics': (CPU,2,False),
    'edit': (GPU,12,True), 'edits-report': (CPU,3,False),
    'cache': (CPU,4,False), 'paraphrase': (GPU,48,True), 'paraphrase-report': (CPU,2,False),
}
GROUPS = {'initial':['calibrate','grid','grid-score'], 'main':['plan','refine','lock','test','report'],
          'mechanism':['bench','variance','diagnostics'],
          'edits':['edit','edits-report'], 'rewrite':['paraphrase','paraphrase-report'],
          'cache':['cache']}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('group',choices=GROUPS)
    parser.add_argument('--temp',choices=['0.5','0'],default='0.5')
    parser.add_argument('--conditions',nargs='+',choices=CONDITIONS,default=CONDITIONS)
    parser.add_argument('--workers',type=int,choices=[1,2,4,8,16,32],default=4)
    parser.add_argument('--after',type=int,help='Optional prerequisite Slurm ID')
    parser.add_argument('--start',choices=STAGES)
    parser.add_argument('--submit',action='store_true')
    args = parser.parse_args()
    stages = GROUPS[args.group]
    if args.start:
        stages = stages[stages.index(args.start):]
    if len(set(args.conditions)) != len(args.conditions):
        parser.error('Duplicate conditions')
    if args.submit and not args.after and not args.start and args.group not in ('cache','initial'):
        for cond in args.conditions:
            file = (ROOT / 'high_tpr' / (cond+'-topk') / 'dev' / ('T'+args.temp) / 'summary.csv'
                    if args.group == 'main' else
                    ROOT / 'frontier' / (cond+'-topk') / 'test' / ('T'+args.temp) / 'summary.csv')
            if not file.is_file() and args.group == 'main':
                baseline = Path(os.environ.get('WATERDIFFUSION_BASELINE_RUN_ROOT', PROJECT / 'runs/2026-12-19'))
                file = baseline / file.relative_to(ROOT)
            if not file.is_file():
                parser.error(f'Missing prerequisite {file}')
    directory = ROOT/'frontier'
    tag = f'{args.group}-T{args.temp}-'+'-'.join(args.conditions)
    file = directory/(tag+'.json')
    dependency = args.after
    if args.submit:
        directory.mkdir(parents=True,exist_ok=True)
        LOGS.mkdir(parents=True,exist_ok=True)
        if file.exists() and not args.start:
            parser.error(f'Already submitted, see {file}')
    ids = json.loads(file.read_text()) if args.submit and file.exists() else {}
    for stage in stages:
        resources,hours,array = STAGES[stage]
        conditions = [c for c in args.conditions if stage != 'variance' or c=='llada-300']
        if not conditions:
            continue
        cmd = ['sbatch','--parsable',*shlex.split(os.getenv('FRONTIER_SBATCH','--account=general')),'--cpus-per-task=4','--requeue',
               '--kill-on-invalid-dep=yes',f'--output={LOGS}/%x-%A_%a.log' ,
               f'--job-name=fr-{stage}-t{args.temp}',f'--time={hours}:00:00',*resources]
        if dependency:
            cmd.append(f'--dependency=afterok:{dependency}')
        if array:
            cmd.append(f'--array=0-{args.workers-1}')
        cmd.extend([RUN,stage,args.temp,*conditions])
        if args.submit:
            job = subprocess.check_output(cmd,cwd=PROJECT,text=True).strip().split(';')[0]
            ids.setdefault(stage,[]).append(dict(job=job,command=cmd))
            save(file,ids)
            dependency = int(job)
            print(stage,job,flush=True)
        else:
            print(stage,cmd)
            dependency = '<previous job>'
if __name__ == '__main__':
    main()
