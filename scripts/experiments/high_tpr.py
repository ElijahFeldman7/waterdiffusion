"""Select high-detection operating points on independent development prompts."""
import argparse
import json
from pathlib import Path

import pandas as pd

from scripts.benchmark import load_prompts, read_rows
from scripts.experiments import common
from scripts.experiments.heldout import ParallelGenerator, DREAM

TARGETS = (.90, .95, .99)
GRID = ['none'] + [common.zurich(d) for d in (4, 5, 6, 7, 8, 10, 12)] + [
    common.joint(d, strength) for d in (3, 4, 5, 6, 8, 10) for strength in (1, 2, 3)]


def cohorts(args):
    source = json.loads(args.split_source.read_text())
    old = json.loads((args.previous / 'splits.json').read_text())
    all_rows = {r['pid']: r for r in load_prompts(10**9)}
    excluded = {all_rows[p]['prompt'] for k in ('dev', 'calibration', 'pilot') for p in source[k]}
    excluded.update(all_rows[p]['prompt'] for p in old['test'])
    excluded.update(r['prompt'] for r in load_prompts(600))
    dev = []
    for pid in source['test']:
        row = all_rows[pid]
        if row['prompt'] not in excluded:
            dev.append(row)
            excluded.add(row['prompt'])
    if len(dev) < 80:
        raise ValueError(f'Only {len(dev)} independent development prompts')
    parts = {'dev': dev, **{k: [all_rows[p] for p in old[k]] for k in ('test', 'calibration')}}
    for rows in parts.values():
        for row in rows:
            row['legacy_seen'] = False
    common.save_config(args.root / 'splits.json', {k: [r['pid'] for r in v] for k, v in parts.items()})
    return parts


def select(summary):
    selections = []
    for target in TARGETS:
        for family in ('zurich', 'joint'):
            candidates = summary[summary.family == family]
            eligible = candidates[candidates.tpr >= target]
            reached = not eligible.empty
            if reached:
                chosen = eligible.sort_values(['log_ppl', 'tpr'], ascending=[True, False]).iloc[0]
            else:
                chosen = candidates.sort_values(['tpr', 'log_ppl'], ascending=[False, True]).iloc[0]
            selections.append(dict(target=target, family=family, reached=reached,
                                   method=chosen.method, dev_tpr=float(chosen.tpr),
                                   dev_log_ppl=float(chosen.log_ppl)))
    return selections


def reuse_test(args, path, rows, methods):
    previous = args.previous / 'test' / path.name
    wanted = {(row['pid'], method): idx % args.num_shards
              for idx, row in enumerate(rows) for method in methods}
    path.mkdir(parents=True, exist_ok=True)
    done = {(r['pid'], r['method']) for r in read_rows(path)}
    for row in read_rows(previous):
        key = row['pid'], row['method']
        if key in wanted and key not in done:
            with (path / f'gen_shard_{wanted[key]}_of_{args.num_shards}.jsonl').open('a') as handle:
                handle.write(json.dumps(row) + '\n')
            done.add(key)
    name = f'ppl_{args.ppl_model.replace("/", "_")}.jsonl'
    if (previous / name).exists():
        scored = {(r['pid'], r['method']) for r in common.read_jsonl(path / name)} if (path / name).exists() else set()
        with (path / name).open('a') as handle:
            for row in common.read_jsonl(previous / name):
                key = row['pid'], row['method']
                if key in wanted and key in done and key not in scored:
                    handle.write(json.dumps(row) + '\n')
                    scored.add(key)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    common.add_options(parser)
    parser.add_argument('stage', choices=['generate', 'score', 'select', 'prepare', 'report'])
    parser.add_argument('--cohort', choices=['dev', 'test'], required=True)
    parser.add_argument('--temp', type=float, required=True)
    parser.add_argument('--previous', type=Path, required=True)
    parser.add_argument('--split-source', type=Path, required=True)
    parser.add_argument('--calibration-source', type=Path, required=True)
    parser.add_argument('--commit-policy', default='topk')
    parser.add_argument('--worker-count', type=int, default=None)
    args = parser.parse_args()
    parts = cohorts(args)
    path = args.root / args.cohort / f'T{args.temp:g}'
    rows = parts[args.cohort]
    lock_path = args.root / 'dev' / path.name / 'locked.json'
    common.save_config(args.root / 'settings.json', dict(model=args.model, revision=args.revision,
        steps=args.steps, seed=args.seed, gen_length=args.gen_length, block_length=args.block_length,
        policy=args.commit_policy, ppl_model=args.ppl_model, grid=GRID, targets=list(TARGETS)))
    null = common.load_frame(args.calibration_source / path.name, parts['calibration'], ['none'])
    if args.cohort == 'dev':
        methods = GRID
    else:
        lock = json.loads(lock_path.read_text())
        if lock['thresholds'] != common.calibrated(null):
            raise ValueError('Calibration changed after selection')
        methods = lock['methods']
    if args.stage == 'prepare':
        reuse_test(args, path, rows, methods)
    elif args.stage == 'generate':
        engine = ParallelGenerator(args)
        for logical_shard in range(args.shard, args.num_shards, args.worker_count or args.num_shards):
            args.shard = logical_shard
            common.generate_run(args, path, rows, methods, args.temp, engine)
    elif args.stage == 'score':
        common.load_frame(path, rows, methods)
        common.ppl(args, [path])
    else:
        frame = common.load_frame(path, rows, methods, args.ppl_model)
        summary = common.summarize(frame, null)
        summary.to_csv(path / 'summary.csv', index=False)
        if args.stage == 'select':
            choices = select(summary)
            common.save_config(lock_path, dict(selections=choices, thresholds=common.calibrated(null),
                methods=list(dict.fromkeys(['none'] + [r['method'] for r in choices]))))
        else:
            results = []
            for target in TARGETS:
                pair = [r for r in lock['selections'] if r['target'] == target]
                token, joint = (next(r for r in pair if r['family'] == f) for f in ('zurich', 'joint'))
                results.append(dict(target=target, token_dev_reached=token['reached'],
                    joint_dev_reached=joint['reached'], **common.paired_comparison(frame, null, joint['method'], token['method'])))
            pd.DataFrame(results).to_csv(path / 'paired.csv', index=False)


if __name__ == '__main__':
    main()
