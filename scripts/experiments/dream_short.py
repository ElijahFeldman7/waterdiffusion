"""Head-to-head Dream comparison of JOLT and dgMARK in a non-saturated short-output regime.

Uses the 500-prompt test and 400-prompt calibration cohorts of the high_tpr
Dream-100 campaign (T=0.5, 100 steps) with the blockwise decoder required by
the parallel dgMARK baseline, so every method is compared under the same
decoder and the same 1% FPR calibration.
"""
import argparse
import json
from pathlib import Path

from scripts.benchmark import load_prompts
from scripts.experiments import common
from scripts.experiments.heldout import DREAM, ParallelGenerator

FOLLOWUP = Path('/scratch/ef594/waterdiffusion-followup')
SPLITS = FOLLOWUP / 'runs/high_tpr/dream-100-topk/splits.json'
REVISION = 'cafd9f3a3442d87c6d976a6f2c9d039e46a421be'
METHODS = ['none', common.dgmark(1), common.dgmark(3), common.dgmark(5),
           common.zurich(5), common.zurich(12),
           common.joint(6, 3), common.joint(8, 3), common.joint(10, 2), common.joint(10, 3)]
TEMP = 0.5


def prompts(cohort='test'):
    all_rows = {r['pid']: r for r in load_prompts(10**9)}
    return [all_rows[pid] for pid in json.loads(SPLITS.read_text())[cohort]]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    common.add_options(parser)
    parser.add_argument('--commit-policy', default='topk')
    parser.add_argument('stage', choices=['generate', 'calibrate', 'score', 'report'])
    args = parser.parse_args()
    args.temperature = [TEMP]
    args.model = DREAM
    args.revision = REVISION
    args.steps = 100
    args.gen_length = 100
    args.block_length = 25
    args.long_comparison = True
    args.root = FOLLOWUP / 'runs/dream_short'
    args.split_source = SPLITS
    test_dir = args.root / 'test' / 'T0.5'
    cal_dir = args.root / 'calibration' / 'T0.5'

    if args.stage == 'generate':
        engine = ParallelGenerator(args)
        engine.detectors.parity.eot_token_id = engine.tokenizer.eos_token_id
        common.generate_run(args, test_dir, prompts(), METHODS, TEMP, engine)
    elif args.stage == 'calibrate':
        engine = ParallelGenerator(args)
        engine.detectors.parity.eot_token_id = engine.tokenizer.eos_token_id
        common.generate_run(args, cal_dir, prompts('calibration'), ['none'], TEMP, engine)
    elif args.stage == 'score':
        common.load_frame(test_dir, prompts(), METHODS)
        common.load_frame(cal_dir, prompts('calibration'), ['none'])
        common.ppl(args, [test_dir])
    else:
        frame = common.load_frame(test_dir, prompts(), METHODS, args.ppl_model)
        null = common.load_frame(cal_dir, prompts('calibration'), ['none'])
        summary = common.summarize(frame, null)
        args.root.mkdir(parents=True, exist_ok=True)
        summary.to_csv(args.root / 'summary.csv', index=False)
        print(summary[['method', 'tpr', 'fpr', 'dlog_ppl', 'detector_score_mean']].round(3).to_string(index=False))


if __name__ == '__main__':
    main()
