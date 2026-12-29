"""Measure V_ord / V_tok, and what order swaps cost, along JOLT-token trajectories.

  measure   replay-style measurement while decoding with token-only delta (GPU)
  report    tables with 95% intervals that resample prompts (CPU)

Both variances are taken at the current operating point: the token reward a_t under the
distribution the tokens are sampled from (q, equal to p at delta=0), and the order reward
Delta under pi_0 proportional to exp(u / tau). The token variance is reported over
  block    masked positions of the active block (the positions that can be committed now)
  all      every masked position, as in the KL bound
  commit   one position drawn from pi_0 (the only token KL that reaches the text this step)
By the value theorem, joint / token-only green gain at equal KL is sqrt(1 + V_ord / V_tok).
pi_0 is deterministic in the real decoder, so the ratio depends on tau. Report several.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from scripts.benchmark import stable_seed
from scripts.experiments import common as c
from scripts.experiments.decoding import generate, tilted_logits

DELTAS = (0, 2, 4, 8)
TAUS = (.25, .5, 1.)
LAMBDAS = (1, 2)
TEMP = .5


class RawLogits:
    """Keeps the untilted logits of the last forward pass."""
    def __init__(self, model):
        self.model, self.last = model, None

    def __call__(self, x):
        out = self.model(x)
        self.last = out.logits
        return out


def variance(weights, values):
    mean = (weights * values).sum(-1, keepdim=True)
    return (weights * (values - mean) ** 2).sum(-1)


class Recorder:
    def __init__(self, raw, probe, every):
        self.raw, self.probe, self.every, self.records = raw, probe, every, []

    def __call__(self, wm, x, cand, proposals, base, gain, logits, start, end, temp, k, step):
        if step % self.every:
            return
        raw = self.raw.last.float()
        rows = (x == wm.core.mask_token_id).nonzero(as_tuple=True)[0]
        vocab = wm.vocab_size
        # The tilt of temperature-scaled logits is delta * a_t / 2. The probe has delta = 1.
        reward = 2 * (tilted_logits(self.probe, x[None], raw, temp)[0, rows, :vocab] - raw[0, rows, :vocab]) / temp
        token = variance((logits[rows, :vocab] / temp).softmax(-1), reward).double()
        in_block = torch.isin(rows, cand)
        raw_logp = raw[0, cand].double().log_softmax(-1).gather(-1, proposals[:, None]).squeeze(-1)
        record = dict(step=step, n_candidates=len(cand), v_tok_all=float(token.sum()), v_tok_block=float(token[in_block].sum()))
        for tau in TAUS:
            pi = (base / tau).softmax(-1)
            record[f'v_ord_{tau:g}'] = float(variance(pi, gain))
            record[f'v_tok_commit_{tau:g}'] = float((pi * token[in_block]).sum())
        reference = base.argmax()
        for strength in LAMBDAS:
            chosen = (base + strength * gain).argmax()
            record.update({f'swapped_{strength}': int(chosen != reference),
                           f'gain_{strength}': float(gain[chosen] - gain[reference]),
                           f'regret_{strength}': float(base[reference] - base[chosen]),
                           f'raw_regret_{strength}': float(raw_logp[reference] - raw_logp[chosen])})
        self.records.append(record)


@torch.no_grad()
def trajectory(model, wm, probe, prompt, mask_id, seed, every=5, length=300, block=25):
    raw = RawLogits(model)
    recorder = Recorder(raw, probe, every)
    torch.manual_seed(seed)
    generate(raw, prompt, wm=wm, steps=length, gen_length=length, block_length=block, temperature=TEMP,
             remasking='low_confidence', mask_id=mask_id, replay=recorder)
    return recorder.records


def measure(args, prompts):
    engine = c.Generator(args)
    probe = engine.watermark(dict(delta=1, order=0))
    args.out.mkdir(parents=True, exist_ok=True)
    path = args.out / f'variance_shard_{args.shard}_of_{args.num_shards}.jsonl'
    c.repair(path)
    done = {(r['pid'], r['delta']) for r in c.read_jsonl(path)} if path.exists() else set()
    with path.open('a') as handle:
        for i, row in enumerate(prompts[args.shard::args.num_shards]):
            chat = engine.tokenizer.apply_chat_template([{'role': 'user', 'content': row['prompt']}],
                                                       add_generation_prompt=True, tokenize=False)
            prompt = engine.tokenizer(chat, return_tensors='pt')['input_ids'].to(engine.device)
            for delta in DELTAS:
                if (row['pid'], delta) in done:
                    continue
                steps = trajectory(engine.model, engine.watermark(dict(delta=delta, order=0)), probe, prompt,
                                   engine.mask, stable_seed(args.seed, row['pid']), args.every)
                handle.write(json.dumps(dict(pid=row['pid'], delta=delta, steps=steps)) + '\n')
                handle.flush()
            print(f'{i + 1} prompts done', flush=True)


def ratio(top, bottom, seed=0):
    """Ratio of means over prompts, with a bootstrap interval that resamples prompts."""
    top, bottom = np.asarray(top, float), np.asarray(bottom, float)
    draws = np.random.default_rng(seed).integers(len(top), size=(2000, len(top)))
    values = top[draws].mean(1) / bottom[draws].mean(1)
    return (top.mean() / bottom.mean(), *np.quantile(values, [.025, .975]))


def report(args, prompts):
    records = [r for p in sorted(args.out.glob('variance_shard_*.jsonl')) for r in c.read_jsonl(p)]
    have, need = {(r['pid'], r['delta']) for r in records}, {(r['pid'], d) for r in prompts for d in DELTAS}
    if have != need:
        raise ValueError(f'Have {len(have & need)}/{len(need)} trajectories')
    write_report(args.out, records)


def write_report(out, records):
    frame = pd.DataFrame([dict(pid=r['pid'], delta=r['delta'], **s) for r in records for s in r['steps']])
    ratios, swaps = [], []
    for delta, group in frame.groupby('delta'):
        mean = group.drop(columns='delta').groupby('pid').mean()
        for tau in TAUS:
            for scope in ('block', 'all', f'commit_{tau:g}'):
                rho, lo, hi = ratio(mean[f'v_ord_{tau:g}'], mean[f'v_tok_{scope}'])
                ratios.append(dict(delta=delta, tau=tau, token_scope=scope.split('_')[0], v_ord=mean[f'v_ord_{tau:g}'].mean(),
                                   v_tok=mean[f'v_tok_{scope}'].mean(), rho=rho, rho_lo=lo, rho_hi=hi,
                                   gain_ratio=np.sqrt(1 + rho), gain_ratio_lo=np.sqrt(1 + lo), gain_ratio_hi=np.sqrt(1 + hi)))
        for s in LAMBDAS:
            tilted = ratio(mean[f'regret_{s}'], mean[f'gain_{s}'])
            raw = ratio(mean[f'raw_regret_{s}'], mean[f'gain_{s}'])
            swaps.append(dict(delta=delta, order=s, swapped=mean[f'swapped_{s}'].mean(), gain=mean[f'gain_{s}'].mean(),
                              regret_per_green=tilted[0], regret_lo=tilted[1], regret_hi=tilted[2],
                              raw_regret_per_green=raw[0], raw_regret_lo=raw[1], raw_regret_hi=raw[2]))
    for name, rows in (('variance_ratio', ratios), ('swap_price', swaps)):
        table = pd.DataFrame(rows)
        table.to_csv(out / f'{name}.csv', index=False)
        print(f'\n{name}\n{table.round(4).to_string(index=False)}')


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('stage', choices=['measure', 'report'])
    c.add_options(parser)
    parser.add_argument('--out', type=Path, default=Path('runs/channel_variance'))
    parser.add_argument('--every', type=int, default=3, help='Record every n-th decoding step')
    parser.add_argument('--prompts', type=int, default=40)
    args = parser.parse_args()
    if args.every % 5 == 0:
        parser.error('--every must not divide the 25-step blocks, or some block positions are never seen')
    prompts = c.splits(args)['pilot'][:args.prompts]
    (measure if args.stage == 'measure' else report)(args, prompts)


if __name__ == '__main__':
    main()
