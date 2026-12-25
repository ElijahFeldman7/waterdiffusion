"""Frozen WaterBench holdout and Dream transfer campaign."""
import argparse
import json
import time
from pathlib import Path

import pandas as pd
import torch

from scripts.benchmark import load_prompts, stable_seed
from scripts.experiments import common
from scripts.experiments.common import joint, zurich, dgmark
from scripts.experiments.parallel_decode import generate
from watermarks.watermark import trim_response

DREAM = 'Dream-org/Dream-v0-Instruct-7B'
LLADA_POINTS = {
    0.0: ['none', zurich(3.5), joint(3, .5), joint(4, .5), dgmark(5), zurich(5, True)],
    0.5: ['none', zurich(5), joint(4, .5), joint(4, 1), dgmark(1), joint(3, 2), dgmark(3), joint(4, 2), dgmark(5)],
}
TRANSFER = ['none', joint(0, 2)] + [zurich(d) for d in (3, 4, 5, 6)] + [joint(3, .5), joint(3, 2), joint(4, 2)]
GRID = ['none', joint(0, 2)] + [zurich(d) for d in range(1, 7)] + [joint(d, s) for d in range(1, 5) for s in (.5, 1, 2)]


def cohorts(args):
    source = json.loads(args.split_source.read_text())
    all_rows = {r['pid']: r for r in load_prompts(10**9)}
    legacy = {r['prompt'] for r in load_prompts(600)}
    excluded = legacy | {all_rows[p]['prompt'] for k in ('dev', 'calibration', 'pilot') for p in source[k]}
    test = [all_rows[p] for p in source['test'] if all_rows[p]['prompt'] not in excluded][:500]
    dev = [all_rows[p] for p in source['dev'][:100]]
    calibration = [all_rows[p] for p in source['calibration']]
    if len(test) != 500 or len(calibration) < 400 or len(dev) != 100:
        raise ValueError('Insufficient independent prompts')
    sets = [{r['prompt'] for r in group} for group in (test, dev, calibration)]
    if any(len(s) != len(g) for s, g in zip(sets, (test, dev, calibration))) or any(sets[i] & sets[j] for i in range(3) for j in range(i)):
        raise ValueError('Duplicate or overlapping prompt text')
    parts = dict(test=test, dev=dev, calibration=calibration)
    for rows in parts.values():
        for row in rows:
            row['legacy_seen'] = row['prompt'] in legacy
    common.save_config(args.root / 'splits.json', {k: [r['pid'] for r in v] for k, v in parts.items()})
    return parts


class ParallelGenerator(common.Generator):
    def __init__(self, args):
        super().__init__(args)
        if args.model == DREAM:
            self.mask = self.model.config.mask_token_id
            self.stops = {self.mask, self.tokenizer.eos_token_id, self.tokenizer.pad_token_id,
                          self.model.config.eos_token_id, self.tokenizer.convert_tokens_to_ids('<|im_end|>')} - {None}
            if max(self.tokenizer.get_vocab().values()) + 1 != len(self.tokenizer.get_vocab()):
                raise ValueError('Dream vocabulary is not contiguous')
            if self.mask >= len(self.tokenizer.get_vocab()):
                raise ValueError('Mask token outside tokenizer vocabulary')

    def run(self, row, name, temperature, replay=None):
        if self.args.model != DREAM and self.args.steps == 300:
            return super().run(row, name, temperature)
        config = common.method(name)
        comparison = getattr(self.args, 'long_comparison', False)
        parity = config['family'] == 'dgmark'
        if parity and (not comparison or name != dgmark()):
            raise ValueError('Native dgMARK requires the original LLaDA single-commit decoder')
        messages = [{'role': 'user', 'content': row['prompt']}]
        if self.args.model == DREAM:
            prompt = self.tokenizer.apply_chat_template(messages, add_generation_prompt=True, return_tensors='pt').to(self.device)
        else:
            chat = self.tokenizer.apply_chat_template(messages, add_generation_prompt=True, tokenize=False)
            prompt = self.tokenizer(chat, return_tensors='pt')['input_ids'].to(self.device)
        length = prompt.shape[1]
        torch.manual_seed(stable_seed(self.args.seed, row['pid']))
        wm = self.watermark(config) if name != 'none' and not parity else None
        self.passes = 0
        common.sync(self.device)
        start = time.perf_counter()
        block_dream = (getattr(self.args, 'block_dream', False)
                       or (comparison and self.args.steps != 300))
        x, diag = generate(self.model, prompt, wm=wm, gen_length=self.args.gen_length, steps=self.args.steps,
                           block_length=self.args.block_length, temperature=temperature, mask_id=self.mask,
                           dream=self.args.model == DREAM, policy=self.args.commit_policy,
                           remasking=config['remasking'], vocab_size=len(self.tokenizer.get_vocab()),
                           min_tokens=getattr(self.args, 'min_tokens', 0), stop_ids=sorted(self.stops),
                           parity=parity, block_dream=block_dream)
        common.sync(self.device)
        elapsed = time.perf_counter() - start
        ids = trim_response(x[0, length:], sorted(self.stops)).tolist()
        completion = self.tokenizer.decode(ids, skip_special_tokens=True)
        if comparison:
            raw = x[0, length:].tolist()
            row = dict(row, raw_ids=raw, first_stop=raw[len(ids)] if len(ids) < len(raw) else None)
        return {**row, **config, 'method': name, 'temperature': temperature, 'prompt_len': length,
                'completion': completion, 'response_ids': ids, 'observed_tokens': len(self.tokenizer.encode(completion, add_special_tokens=False)),
                'gpu_name': self.gpu_name, 'gen_time': elapsed, 'forward_passes': self.passes,
                'forward_passes_per_token': self.passes / len(ids) if ids else None,
                'frac_order_changed': diag['order_changed'] / diag['n_committed'],
                'frac_steps_changed': diag['changed_steps'] / diag['n_steps'], **self.detectors.score(ids, length)}


def points(args, stage, path):
    if args.cohort == 'calibration':
        return ['none']
    if args.model != DREAM:
        return [m for m in LLADA_POINTS[args.temp] if args.steps == 300 or common.method(m)['family'] != 'dgmark']
    if args.cohort == 'dev':
        if stage == 'refine':
            return GRID if json.loads((path / 'transfer_plan.json').read_text())['refine'] else TRANSFER
        if stage in ('select', 'score-final'):
            return GRID if json.loads((path / 'transfer_plan.json').read_text())['refine'] else TRANSFER
        return TRANSFER
    return json.loads((path.parent.parent / 'dev' / path.name / 'locked.json').read_text())['methods']


def choose_regions(summary):
    token = summary[summary.family == 'zurich']
    order = summary[summary.family == 'joint']
    out = []
    for target in (.075, .175, .275):
        candidates = [(a, b) for a in token.itertuples() for b in order.itertuples()
                      if abs(a.dlog_ppl - b.dlog_ppl) <= .025 and abs(a.dlog_ppl - target) <= .05]
        if not candidates:
            out.append(dict(target=target, matched=False))
            continue
        a, b = max(candidates, key=lambda p: (min(p[0].tpr, p[1].tpr), p[1].tpr, -abs(p[0].dlog_ppl-target)))
        out.append(dict(target=target, matched=True, token=a.method, joint=b.method,
                        token_cost=a.dlog_ppl, joint_cost=b.dlog_ppl))
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    common.add_options(parser)
    parser.add_argument('stage', choices=['generate', 'score', 'plan', 'refine', 'score-final', 'select', 'report', 'check'])
    parser.add_argument('--cohort', choices=['calibration', 'dev', 'test'], required=True)
    parser.add_argument('--temp', type=float, choices=[0, .5], required=True)
    parser.add_argument('--split-source', type=Path, required=True)
    parser.add_argument('--calibration-source', type=Path)
    parser.add_argument('--commit-policy', choices=['topk', 'sequential'], default='topk')
    args = parser.parse_args()
    if args.gen_length != 300 or args.steps not in (100, 300) or not 0 <= args.shard < args.num_shards:
        parser.error('Expected 300 generated tokens, 100 or 300 steps and valid shards')
    common.save_config(args.root / 'settings.json', dict(model=args.model, revision=args.revision, seed=args.seed,
        steps=args.steps, gen_length=args.gen_length, block_length=args.block_length, policy=args.commit_policy,
        ppl_model=args.ppl_model, gamma=.25, context=-1, split_source=str(args.split_source)))
    parts = cohorts(args)
    path = args.root / args.cohort / f'T{args.temp:g}'
    if args.stage == 'check':
        engine = ParallelGenerator(args)
        for name in ('none', zurich(2), joint(2, 1)):
            result = engine.run(parts['dev'][0], name, args.temp)
            print(name, result['forward_passes'], result['observed_tokens'], result['green_score'], flush=True)
        return
    methods = points(args, args.stage, path)
    rows = parts[args.cohort]
    if args.stage in ('generate', 'refine'):
        if args.stage == 'refine' and methods == TRANSFER:
            return
        common.generate_run(args, path, rows, methods, args.temp, ParallelGenerator(args))
    elif args.stage in ('score', 'score-final'):
        common.load_frame(path, rows, methods)
        common.ppl(args, [path])
    else:
        cal_path = args.calibration_source / f'T{args.temp:g}' if args.calibration_source else args.root / 'calibration' / f'T{args.temp:g}'
        null = common.load_frame(cal_path, parts['calibration'], ['none'])
        if args.model == DREAM and args.cohort == 'test':
            lock = json.loads((args.root / 'dev' / path.name / 'locked.json').read_text())
            if common.calibrated(null) != lock['thresholds']:
                raise ValueError('Calibration thresholds changed after the development lock')
        frame = common.load_frame(path, rows, methods, args.ppl_model)
        summary = common.summarize(frame, null)
        summary.to_csv(path / 'summary.csv', index=False)
        if args.stage == 'plan':
            regions = choose_regions(summary)
            common.save_config(path / 'transfer_plan.json', dict(refine=not all(r['matched'] for r in regions), regions=regions))
        elif args.stage == 'select':
            regions = choose_regions(summary)
            fixed = [m for m in LLADA_POINTS[args.temp] if common.method(m)['family'] != 'dgmark' and not common.method(m)['remasking'] == 'random']
            selected = list(dict.fromkeys(TRANSFER + fixed + [r[k] for r in regions if r['matched'] for k in ('token', 'joint')]))
            common.save_config(path / 'locked.json', dict(methods=selected, regions=regions, thresholds=common.calibrated(null)))
        else:
            pairs = [(a, b) for a in methods if common.method(a)['family'] == 'joint' for b in methods if common.method(b)['family'] in ('zurich', 'dgmark')]
            pd.DataFrame([common.paired_comparison(frame, null, a, b) for a, b in pairs]).to_csv(path / 'paired.csv', index=False)


if __name__ == '__main__':
    main()
