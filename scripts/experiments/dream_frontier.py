"""Focused intermediate-strength Dream evaluation on the held-out test split.

Extends runs/high_tpr/dream-300-topk/test/T0.5 (500 prompts, T=0.5, 300 steps)
with intermediate JOLT strengths and the missing quality/order baselines, using
the same 400-unwatermarked-response calibration as the held-out campaign.
"""
import argparse
import json
from pathlib import Path

from scripts.benchmark import load_prompts, read_rows
from scripts.experiments import common
from scripts.experiments.heldout import DREAM, ParallelGenerator

FOLLOWUP = Path('/scratch/ef594/waterdiffusion-followup')
SOURCE = FOLLOWUP / 'runs/high_tpr/dream-300-topk/test/T0.5'
CALIBRATION = FOLLOWUP / 'runs/heldout/dream-300-topk/calibration/T0.5'
SPLITS = FOLLOWUP / 'runs/high_tpr/dream-300-topk/splits.json'
REVISION = 'cafd9f3a3442d87c6d976a6f2c9d039e46a421be'
NEW = [common.joint(5, 3), common.joint(10, 2), common.joint(8, 3),
       common.zurich(5), common.dgmark(), common.zurich(3, True)]
REUSE = ['none', common.joint(10, 3), common.zurich(12)]
ALL = list(dict.fromkeys(REUSE + NEW))
TEMP = 0.5


def prompts(cohort='test'):
    all_rows = {r['pid']: r for r in load_prompts(10**9)}
    return [all_rows[pid] for pid in json.loads(SPLITS.read_text())[cohort]]


def append_jsonl(path, rows):
    with path.open('a') as handle:
        for row in rows:
            handle.write(json.dumps(row) + '\n')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    common.add_options(parser)
    parser.add_argument('--commit-policy', default='topk')
    parser.add_argument('stage', choices=['prepare', 'generate', 'score', 'report'])
    args = parser.parse_args()
    args.temperature = [TEMP]
    args.model = DREAM
    args.revision = REVISION
    args.steps = 300
    args.gen_length = 300
    args.block_length = 25
    args.root = FOLLOWUP / 'runs/dream_frontier'
    args.split_source = SPLITS
    args.long_comparison = True
    path = args.root / 'test' / 'T0.5'
    rows = prompts()
    tag = f'ppl_{args.ppl_model.replace("/", "_")}.jsonl'

    if args.stage == 'prepare':
        path.mkdir(parents=True, exist_ok=True)
        index = {row['pid']: i for i, row in enumerate(rows)}
        for shard in range(args.num_shards):
            out = path / f'gen_shard_{shard}_of_{args.num_shards}.jsonl'
            have = {(r['pid'], r['method']) for r in read_rows(path)} if out.exists() else set()
            add = [r for r in read_rows(SOURCE) if r['method'] in REUSE and
                   index[r['pid']] % args.num_shards == shard and (r['pid'], r['method']) not in have]
            append_jsonl(out, add)
        target = path / tag
        have = {(r['pid'], r['method']) for r in common.read_jsonl(target)} if target.exists() else set()
        keep = {(r['pid'], r['method']) for r in read_rows(SOURCE) if r['method'] in REUSE}
        append_jsonl(target, [r for r in common.read_jsonl(SOURCE / tag)
                              if (r['pid'], r['method']) in keep and (r['pid'], r['method']) not in have])
    elif args.stage == 'generate':
        engine = ParallelGenerator(args)
        engine.detectors.parity.eot_token_id = engine.tokenizer.eos_token_id
        common.generate_run(args, path, rows, NEW, TEMP, engine)
    elif args.stage == 'score':
        common.load_frame(path, rows, ALL)
        common.ppl(args, [path])
    else:
        frame = common.load_frame(path, rows, ALL, args.ppl_model)
        null = common.load_frame(CALIBRATION, prompts('calibration'), ['none'])
        summary = common.summarize(frame, null)
        args.root.mkdir(parents=True, exist_ok=True)
        summary.to_csv(args.root / 'summary.csv', index=False)
        print(summary[['method', 'tpr', 'fpr', 'dlog_ppl']].round(3).to_string(index=False))


if __name__ == '__main__':
    main()
