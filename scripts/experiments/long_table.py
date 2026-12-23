"""WaterBench QA, development-locked detection and cost comparisons."""
import argparse
import json
from itertools import product
from pathlib import Path

import pandas as pd

from scripts.benchmark import load_prompts, stable_seed
from scripts.experiments import common as c
from scripts.experiments.heldout import DREAM, ParallelGenerator

GRID = {
    'DLM-KGW': [c.zurich(d, True) for d in (1, 2, 3, 4)],
    'Token-only': [c.zurich(d) for d in (2, 3, 4, 5, 6)],
    'dgMARK': [c.dgmark()],
    'JOLT': [c.joint(d, s) for d in (2, 3, 4, 5) for s in (.5, 1)],
}
RANDOM_NULL = c.zurich(0, True)
DEV = ['none', RANDOM_NULL] + sum(GRID.values(), [])
PREFIXES = (32, 64, 96, 128)
TARGET = .90
BAND = .05
TEMP = .8


def cohorts():
    rows = [r for r in load_prompts(10**9) if r['source'].startswith('2-')]
    unique = {r['prompt']: r for r in rows}
    rows = sorted(unique.values(), key=lambda r: stable_seed('long-qa-v1', r['pid']))
    if len(rows) < 388:
        raise ValueError('Incomplete QA corpus')
    for r in rows:
        r['legacy_seen'] = True
        r['prompt'] = r['prompt'].replace('within 300 words', 'in 150 to 180 words with an explanation')
    # Reserve the previously unused tail of the 384-token campaign for evaluation.
    return dict(pilot=rows[:4], dev=rows[4:44], calibration=rows[44:284], test=rows[308:388])


class TableGenerator(ParallelGenerator):
    def run(self, row, name, temperature, replay=None):
        record = super().run(row, name, temperature)
        ids = self.tokenizer.encode(record['completion'], add_special_tokens=False)
        if len(ids) < max(PREFIXES):
            raise ValueError(f"Insufficient visible text for {row['pid']} {name}")
        record['scored_ids'] = ids
        record.update(self.detectors.score(ids, record['prompt_len']))
        grams = list(zip(ids, ids[1:], ids[2:], ids[3:]))
        record['repeat4'] = 1 - len(set(grams)) / len(grams)
        for size in PREFIXES:
            scores = self.detectors.score(ids[:size], record['prompt_len'])
            for key in ('green_score', 'dg_score'):
                record[f'{key}_{size}'] = scores[key]
        return record


def select(summary):
    # Minimum measured cost at the detection target, with explicit misses.
    def best(grid):
        return min(grid, key=lambda m: (max(0, TARGET - summary.at[m, 'tpr']),
                                        summary.at[m, 'dlog_ppl'], -summary.at[m, 'tpr']))

    chosen = {label: best(grid) for label, grid in GRID.items()}
    # Independent secondary comparison at a common cost, symmetric in the two arms.
    def rank(pair):
        costs = [summary.at[m, 'dlog_ppl'] for m in pair]
        rates = [summary.at[m, 'tpr'] for m in pair]
        gap = abs(costs[0] - costs[1])
        return (max(0, gap - BAND), abs(sum(rates) / 2 - TARGET), sum(costs), gap)

    pair = min(product(GRID['JOLT'], GRID['Token-only']), key=rank)
    fixed = c.zurich(c.method(chosen['JOLT'])['delta'])
    return chosen, {'matched_cost': pair, 'fixed_delta': (chosen['JOLT'], fixed),
                    'random_order_cost': (RANDOM_NULL, 'none'),
                    'DLM_bias': (chosen['DLM-KGW'], RANDOM_NULL)}


def test_methods(lock):
    names = ['none', *lock['methods'].values()]
    for pair in lock['pairs'].values():
        names.extend(pair)
    return list(dict.fromkeys(names))


def generate(args, parts):
    engine = TableGenerator(args)
    if args.model == DREAM:
        engine.detectors.parity.eot_token_id = engine.tokenizer.eos_token_id
    if args.stage == 'pilot':
        pilot = args.root / 'pilot'
        methods = ['none', c.dgmark(), c.joint(3, .5), c.zurich(4), c.zurich(3, True)]
        c.generate_run(args, pilot, parts['pilot'], methods, TEMP, engine)
        for row in c.read_jsonl(pilot / f'gen_shard_{args.shard}_of_{args.num_shards}.jsonl'):
            if len(set(row['scored_ids'])) < 32:
                raise RuntimeError(f"Degenerate pilot: {row['pid']} {row['method']}")
    elif args.stage == 'dev':
        c.generate_run(args, args.root / 'dev', parts['dev'], DEV, TEMP, engine)
        c.generate_run(args, args.root / 'calibration', parts['calibration'], ['none'], TEMP, engine)
    else:
        lock = json.loads((args.root / 'lock.json').read_text())
        c.generate_run(args, args.root / 'test', parts['test'], test_methods(lock), TEMP, engine)


def at_length(frame, size):
    if size == 'full':
        return frame
    return frame.assign(green_score=frame[f'green_score_{size}'], dg_score=frame[f'dg_score_{size}'])


def report(root, frame, null, summary, lock):
    chosen = lock['methods']
    table = summary.loc[list(chosen.values())].copy()
    table.insert(0, 'label', list(chosen))
    table.insert(0, 'model', root.name)
    table['target_met'] = table.tpr >= TARGET
    table['dev_tpr'] = pd.Series(lock['dev_tpr'])
    table['dev_target_met'] = table.dev_tpr >= TARGET
    table['test_matched'] = table.dlog_ppl.max() - table.dlog_ppl.min() <= BAND
    pairs = dict(lock['pairs'])
    for label in ('Token-only', 'dgMARK', 'DLM-KGW'):
        pairs[f'JOLT vs {label}'] = (chosen['JOLT'], chosen[label])
    contrasts, lengths = [], []
    for size in (*PREFIXES, 'full'):
        data, calibration = at_length(frame, size), at_length(null, size)
        thresholds = c.calibrated(calibration)
        for method, rows in data.groupby('method'):
            column = c.score_column(rows.family.iloc[0])
            threshold = thresholds[column]
            lengths.append(dict(method=method, tokens=size, n=len(rows), threshold=threshold,
                                tpr=(rows[column] > threshold).mean(),
                                fpr=(data.loc[data.method == 'none', column] > threshold).mean(),
                                calibration_fpr=(calibration[column] > threshold).mean()))
        for label, (left, right) in pairs.items():
            result = c.paired_comparison(data, calibration, left, right)
            result['dev_cost_gap'] = lock['costs'][left] - lock['costs'][right]
            result['cost_matched'] = max(abs(result['dev_cost_gap']), abs(result['quality_difference'])) <= BAND
            contrasts.append(dict(contrast=label, tokens=size, **result))
    pd.DataFrame(contrasts).to_csv(root / 'paired.csv', index=False)
    pd.DataFrame(lengths).to_csv(root / 'prefix.csv', index=False)
    temp = root / 'table.tmp'
    table.to_csv(temp)
    temp.replace(root / 'table.csv')
    files = [root.parent / model / 'table.csv' for model in ('llada', 'dream')]
    if all(file.exists() for file in files):
        combined = pd.concat([pd.read_csv(file) for file in files], ignore_index=True)
        combined = combined[['model', 'label', 'tpr', 'dlog_ppl', 'green_rate']]
        combined.columns = ['Model', 'Method', 'TPR ↑', 'Δlog PPL ↓', 'Green rate ↑']
        combined.to_csv(temp, index=False)
        temp.replace(root.parent / 'comparison.csv')
    print(table[['label', 'tpr', 'dlog_ppl', 'green_rate', 'fpr', 'mean_tokens', 'repeat4']])


def score(args, parts):
    dev = args.stage == 'select'
    split = 'dev' if dev else 'test'
    path = args.root / split
    lock_path = args.root / 'lock.json'
    null = c.load_frame(args.root / 'calibration', parts['calibration'], ['none'])
    lock = None if dev else json.loads(lock_path.read_text())
    methods = DEV if dev else test_methods(lock)
    c.load_frame(path, parts[split], methods)
    c.cmd_ppl(argparse.Namespace(run_dir=str(path), ppl_model=args.ppl_model,
                                 batch_size=args.batch_size, separate_completion=True))
    frame = c.load_frame(path, parts[split], methods, args.ppl_model)
    summary = c.summarize(frame, null).set_index('method')
    summary['repeat4'] = frame.groupby('method').repeat4.mean()
    summary.to_csv(path / 'summary.csv')
    if not (summary.n_quality_pairs == len(parts[split])).all():
        raise ValueError('Missing paired PPL values')
    thresholds = {str(n): c.calibrated(at_length(null, n)) for n in (*PREFIXES, 'full')}
    if dev:
        chosen, pairs = select(summary)
        c.save_config(lock_path, dict(methods=chosen, pairs={k: list(v) for k, v in pairs.items()},
                                     thresholds=thresholds, costs=summary.dlog_ppl.to_dict(),
                                     dev_tpr=summary.tpr.to_dict(), target=TARGET, band=BAND))
    else:
        if lock['thresholds'] != thresholds:
            raise ValueError('Calibration changed')
        report(args.root, frame, null, summary, lock)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    c.add_options(parser)
    parser.add_argument('stage', choices=['pilot', 'dev', 'select', 'test', 'report'])
    parser.set_defaults(gen_length=256, steps=256, block_length=32, batch_size=1,
                        long_comparison=True, min_tokens=160, commit_policy='topk')
    args = parser.parse_args()
    parts = cohorts()
    c.save_config(args.root / 'settings.json', dict(model=args.model, revision=args.revision,
        seed=args.seed, temperature=TEMP, gen_length=args.gen_length, steps=args.steps,
        min_tokens=args.min_tokens, block_length=args.block_length, ppl_model=args.ppl_model,
        target=TARGET, band=BAND, prefixes=list(PREFIXES), random_null=RANDOM_NULL,
        grid=GRID, splits={key: [r['pid'] for r in rows] for key, rows in parts.items()}))
    if args.stage in ('pilot', 'dev', 'test'):
        generate(args, parts)
    else:
        score(args, parts)
