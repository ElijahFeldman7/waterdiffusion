"""Controlled Dream-7B watermark experiment on an AlpacaFarm subset.

Mirrors the LLaDA AlpacaFarm protocol (25-token blocks, one commit per step,
300 tokens/steps, T=0.5) on a deterministic 200-prompt subset of the held-out
AlpacaFarm test prompts.  Stop tokens are suppressed for the first 192
generated positions so Dream-7B cannot terminate early with an empty or tiny
response, and the unwatermarked calibration prompts are drawn from AlpacaFarm
outside the held-out test set to remove the source-mix mismatch of the earlier
mixed-task calibration.
"""
import argparse
import json
from pathlib import Path

import pandas as pd

from scripts.benchmark import load_prompts, stable_seed
from scripts.experiments import common
from scripts.experiments.heldout import DREAM, ParallelGenerator

FOLLOWUP = Path('/scratch/ef594/waterdiffusion-followup')
SPLITS = FOLLOWUP / 'runs/high_tpr/dream-300-topk/splits.json'
REVISION = 'cafd9f3a3442d87c6d976a6f2c9d039e46a421be'
TEST_SIZE = 200
CAL_SIZE = 200
TEMP = 0.5
STEPS = 300
GEN_LENGTH = 300
BLOCK_LENGTH = 25
MIN_TOKENS = 192
# Report the previously selected Dream operating points, a moderate JOLT point
# from the long-form QA experiment, and the parity baseline.
METHODS = [
    'none',
    common.zurich(5),
    common.zurich(12),
    common.joint(6, 1),
    common.joint(10, 3),
    common.dgmark(),
]


def cohorts():
    source = json.loads(SPLITS.read_text())
    all_rows = {r['pid']: r for r in load_prompts(10**9)}
    heldout = [all_rows[pid] for pid in source['test']]
    if not all(r['source'] == '5-1_alpacafarm.jsonl' for r in heldout):
        raise ValueError('Held-out test split is expected to be AlpacaFarm only')
    test = sorted(heldout, key=lambda r: stable_seed('dream-controlled-v1', 'test', r['pid']))[:TEST_SIZE]
    # Keep calibration disjoint from the entire 500-prompt held-out set, not
    # only the 200-prompt evaluation subset.
    heldout_ids = {r['pid'] for r in heldout}
    pool = [r for r in all_rows.values()
            if r['source'] == '5-1_alpacafarm.jsonl' and r['pid'] not in heldout_ids]
    calibration = sorted(pool, key=lambda r: stable_seed('dream-controlled-v1', 'calibration', r['pid']))[:CAL_SIZE]
    if len(test) != TEST_SIZE or len(calibration) != CAL_SIZE:
        raise ValueError(f'Insufficient AlpacaFarm prompts: test={len(test)}, calibration={len(calibration)}')
    if {r['pid'] for r in test} & {r['pid'] for r in calibration}:
        raise ValueError('Test and calibration prompts overlap')
    parts = {'test': test, 'calibration': calibration}
    for rows in parts.values():
        for row in rows:
            row['legacy_seen'] = False
    return parts


def configure(args):
    args.temperature = [TEMP]
    args.model = DREAM
    args.revision = REVISION
    args.steps = STEPS
    args.gen_length = GEN_LENGTH
    args.block_length = BLOCK_LENGTH
    args.min_tokens = MIN_TOKENS
    args.long_comparison = True
    args.block_dream = True
    args.commit_policy = 'topk'
    args.batch_size = 2
    args.root = Path('runs/dream_controlled_alpaca200')
    return args


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    common.add_options(parser)
    parser.add_argument('stage', choices=['generate', 'post', 'score', 'report'])
    args = configure(parser.parse_args())
    common.save_config(args.root / 'settings.json', dict(
        model=args.model, revision=args.revision, ppl_model=args.ppl_model, seed=args.seed,
        temperature=TEMP, steps=STEPS, gen_length=GEN_LENGTH, block_length=BLOCK_LENGTH,
        min_tokens=MIN_TOKENS, block_dream=True, commit_policy=args.commit_policy,
        methods=METHODS, test_size=TEST_SIZE, calibration_size=CAL_SIZE,
        split_source=str(SPLITS), test_split='AlpacaFarm heldout, hashed 200 subset',
        calibration_split='AlpacaFarm outside heldout test, hashed 200 subset'))
    parts = cohorts()
    test_dir = args.root / 'test' / 'T0.5'
    cal_dir = args.root / 'calibration' / 'T0.5'

    if args.stage == 'generate':
        engine = ParallelGenerator(args)
        engine.detectors.parity.eot_token_id = engine.tokenizer.eos_token_id
        common.generate_run(args, test_dir, parts['test'], METHODS, TEMP, engine)
        common.generate_run(args, cal_dir, parts['calibration'], ['none'], TEMP, engine)
    elif args.stage == 'score':
        common.load_frame(test_dir, parts['test'], METHODS)
        common.ppl(args, [test_dir])
    else:
        if args.stage == 'post':
            common.load_frame(test_dir, parts['test'], METHODS)
            common.ppl(args, [test_dir])
        frame = common.load_frame(test_dir, parts['test'], METHODS, args.ppl_model)
        null = common.load_frame(cal_dir, parts['calibration'], ['none'])
        summary = common.summarize(frame, null)
        summary.to_csv(args.root / 'summary.csv', index=False)
        pairs = [
            (common.joint(10, 3), common.zurich(12)),
            (common.joint(10, 3), common.zurich(5)),
            (common.joint(6, 1), common.zurich(5)),
            (common.joint(6, 1), common.zurich(12)),
            (common.joint(10, 3), common.dgmark()),
            (common.joint(6, 1), common.dgmark()),
            (common.zurich(12), common.dgmark()),
        ]
        pd.DataFrame([common.paired_comparison(frame, null, a, b) for a, b in pairs]).to_csv(
            args.root / 'paired.csv', index=False)
        diagnostics = []
        for name, group in frame.groupby('method'):
            diagnostics.append(dict(
                method=name, n=len(group), mean_tokens=group.n_tokens.mean(),
                min_tokens=group.n_tokens.min(), median_tokens=group.n_tokens.median(),
                max_tokens=group.n_tokens.max(),
                frac_empty=(group.n_tokens == 0).mean(),
                frac_scorable=(group.n_scored_green > 0).mean(),
                mean_scorable_pairs=group.n_scored_green.mean(),
                mean_log_ppl=group.log_ppl.mean()))
        pd.DataFrame(diagnostics).to_csv(args.root / 'diagnostics.csv', index=False)
        print(summary[['method', 'tpr', 'fpr', 'dlog_ppl', 'mean_tokens',
                       'n_quality_pairs', 'detector_score_mean']].round(3).to_string(index=False))


if __name__ == '__main__':
    main()
