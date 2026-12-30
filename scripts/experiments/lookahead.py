"""Can a one-step lookahead beat JOLT-token with the same number of forward passes?

  generate   calibration text and every method on the 80 pilot prompts, at 300 and 100 steps (GPU)
  score      perplexity and judge ratings, then the report (GPU)
  report     tables only (CPU)

Methods (B = 3):
  token      JOLT-token, three independent drafts. Draft 0 is the one-pass baseline. The draft
             with the highest detection score is "best of 3", the baseline with equal compute.
  position   One set of token proposals. The candidates commit the top k positions by u + Delta,
             with the last pick swapped for the next-ranked one. The best u + J is kept.
  proposal   Three independent draws of the token proposals. Each commits its own k most confident
             positions, so every candidate is an ordinary JOLT-token step. The highest J is kept.
  dgMARK     B = 3, only at 300 steps (the authors' decoder commits one token per step).

J is the expected number of green pairs above chance in the active block, under the model's
beliefs after the commit. Like the detector, it counts a repeated pair once and ignores text
after a stop token. The forward pass of the kept candidate is reused for the next step, and
identical candidates are run once, so a lookahead costs at most 3 passes per step.

The comparison is made at equal TPR and at equal mean detection score. A lookahead "wins" if its
perplexity is lower than best of 3 (interval below zero) without clearly more repetition or lower
ratings. This is a pilot on development prompts with many settings, so a win needs a separate test.
"""
import argparse
import gc
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from scripts.benchmark import stable_seed
from scripts.experiments import common as c
from scripts.experiments.decoding import tilted_logits
from watermarks.watermark import _gumbel, trim_response

BEAM = 3
TEMP = .5
PRICE = 1.  # lambda of the position lookahead, in nats of confidence per green pair
STEPS = (300, 100)
TOKEN = (1, 2, 3, 4, 6, 8)
LOOK = (0, 2, 3, 4, 6)
MODES = ('position', 'proposal')
MARGINS = dict(repeat4=.02, rating=.25)


def draft(delta, index):
    return f'token:delta={delta:g},draft={index}'


def look(mode, delta):
    return f'{mode}:delta={delta:g},beam={BEAM}'


LOOKAHEADS = [look(m, d) for m in MODES for d in LOOK]


def methods(steps):
    return (['none'] + [draft(d, i) for d in TOKEN for i in range(BEAM)] + LOOKAHEADS
            + ([c.dgmark(BEAM)] if steps == 300 else []))


# ---------------------------------------------------------------- decoder

def expected_green(wm, y, logits, left, right, temperature, mask_id, stops):
    """J over the pairs that end in [left, right]. y[0] is the last prompt token, the response starts at 1."""
    mask = y == mask_id
    t = torch.arange(max(left, 2), min(right + 1, len(y)), device=y.device)
    context, context_p = wm._belief(t - 1, y, mask, logits, temperature)
    token, token_p = wm._belief(t, y, mask, logits, temperature)
    green = wm._G(context[:, :, None], token[:, None, :])
    value = (context_p[:, :, None] * green * token_p[:, None, :]).sum((1, 2)) - wm.gamma
    # The detector counts each distinct pair once.
    place = torch.arange(len(y), device=y.device)
    pair = torch.zeros_like(y)
    pair[1:] = y[:-1] * wm.vocab_size + y[1:]
    known = torch.zeros_like(mask)
    known[2:] = ~mask[1:-1] & ~mask[2:]
    repeated = ((pair[t, None] == pair[None]) & known[t, None] & known[None] & (place[None] < t[:, None])).any(1)
    # The response is cut at its first stop token.
    stop = (torch.isin(y, stops) & ~mask & (place > 0)).nonzero(as_tuple=True)[0]
    cut = t >= stop[0] if len(stop) else torch.zeros_like(repeated)
    return float(value.masked_fill(repeated | cut, 0).sum())


@torch.no_grad()
def decode(model, prompt, *, wm, mode, beam, steps, gen_length, block_length, temperature, mask_id, vocab_size, stops):
    """Blockwise LLaDA decoding. With beam=1 this is JOLT-token (wm.delta > 0) or the plain decoder (wm=None)."""
    offset = prompt.shape[1] - 1  # logits and positions are kept relative to the last prompt token
    x = prompt.new_full((1, offset + 1 + gen_length), mask_id)
    x[:, :offset + 1] = prompt
    stops = torch.tensor(sorted(set(stops) - {mask_id}), device=x.device)
    passes = 0

    def beliefs(states):
        nonlocal passes
        passes += len(states)
        out = model(states).logits[:, offset:].float()
        out[..., vocab_size:] = -torch.inf
        out[..., mask_id] = -torch.inf
        tilt = wm is not None and wm.delta > 0 and (states == mask_id).any()  # nothing to tilt once complete
        return [tilted_logits(wm, s[None, offset:], o[None], temperature)[0] if tilt else o for s, o in zip(states, out)]

    def propose(scores):
        noisy = scores + temperature * _gumbel(scores.shape, x.device) if temperature else scores
        tokens = noisy.argmax(-1)
        return tokens, scores.log_softmax(-1).gather(-1, tokens[:, None]).squeeze(-1)

    logits = beliefs(x)[0]
    nblocks = gen_length // block_length
    branched = changed = 0
    for block in range(nblocks):
        left, right = 1 + block * block_length, 1 + (block + 1) * block_length
        budget = steps // nblocks + int(block < steps % nblocks)
        for step in range(budget):
            y = x[0, offset:]
            mask = y == mask_id
            cand = mask[left:right].nonzero(as_tuple=True)[0] + left
            count = block_length // budget + int(step < block_length % budget)
            if count == 0:
                continue
            scores = logits[cand].double()
            options = {}  # committed (position, token) pairs -> confidence
            for index in range(beam if mode == 'proposal' else 1):
                tokens, confidence = propose(scores)
                if mode == 'position' and beam > 1:
                    gain = wm.order_gain(cand, tokens, y, mask, logits, 1, len(y), temperature or 1.)
                    order = (confidence + PRICE * gain).argsort(descending=True, stable=True)
                    picks = [torch.cat([order[:count - 1], order[i:i + 1]])
                             for i in range(count - 1, min(count - 1 + beam, len(cand)))]
                else:
                    picks = [confidence.topk(count).indices]
                for pick in picks:
                    key = tuple(sorted(zip(cand[pick].tolist(), tokens[pick].tolist())))
                    options.setdefault(key, float(confidence[pick].sum()))
            states = x.repeat(len(options), 1)
            for state, key in zip(states, options):
                positions, tokens = zip(*key)
                state[offset + torch.tensor(positions, device=x.device)] = torch.tensor(tokens, device=x.device)
            last = block == nblocks - 1 and step == budget - 1
            following = beliefs(states) if len(options) > 1 or not last else [None]
            best = 0
            if len(options) > 1:
                values = [expected_green(wm, s[offset:], l, left, right, temperature or 1., mask_id, stops)
                          for s, l in zip(states, following)]
                if mode == 'position':
                    values = [conf + PRICE * v for conf, v in zip(options.values(), values)]
                best = int(np.argmax(values))
                branched += 1
                changed += int(best > 0)
            x, logits = states[best:best + 1].clone(), following[best]
    if (x[0, offset + 1:] == mask_id).any():
        raise RuntimeError('Incomplete generation')
    return x, dict(forward_passes=passes, frac_steps_branched=branched / steps, frac_steps_changed=changed / steps)


class LookaheadGenerator(c.Generator):
    def run(self, row, name, temperature, replay=None):
        name = str(name)
        if name.startswith('dgmark'):
            return super().run(row, name, temperature)
        mode, _, params = name.partition(':')
        values = {k: float(v) for k, v in (p.split('=') for p in params.split(',') if p)}
        delta, beam, index = values.get('delta', 0), int(values.get('beam', 1)), int(values.get('draft', 0))
        chat = self.tokenizer.apply_chat_template([{'role': 'user', 'content': row['prompt']}],
                                                  add_generation_prompt=True, tokenize=False)
        prompt = self.tokenizer(chat, return_tensors='pt')['input_ids'].to(self.device)
        # Extra drafts need their own seeds. Everything else uses the seed of the earlier experiments.
        torch.manual_seed(stable_seed(self.args.seed, row['pid'], *([f'draft{index}'] if index else [])))
        c.sync(self.device)
        start = time.perf_counter()
        x, diag = decode(self.model, prompt, wm=None if mode == 'none' else self.watermark(dict(delta=delta, order=0)),
                         mode=mode, beam=beam, steps=self.args.steps, gen_length=self.args.gen_length,
                         block_length=self.args.block_length, temperature=temperature, mask_id=self.mask,
                         vocab_size=len(self.tokenizer.get_vocab()), stops=self.stops)
        c.sync(self.device)
        elapsed = time.perf_counter() - start
        ids = trim_response(x[0, prompt.shape[1]:], sorted(self.stops)).tolist()
        return {**row, 'family': mode, 'delta': delta, 'beam': beam, 'draft': index, 'method': name,
                'temperature': temperature, 'prompt_len': prompt.shape[1], 'response_ids': ids,
                'completion': self.tokenizer.decode(ids, skip_special_tokens=True), 'gpu_name': self.gpu_name,
                'gen_time': elapsed, **diag, **self.detectors.score(ids, prompt.shape[1])}


# ---------------------------------------------------------------- stages

def runs(args, parts):
    for steps in STEPS:
        base = args.out / f'steps{steps}'
        yield steps, base / 'calibration', parts['calibration'], ['none']
        yield steps, base / 'pilot', parts['pilot'], methods(steps)


def generate(args, parts):
    engine = LookaheadGenerator(args)
    for steps, path, rows, names in runs(args, parts):
        args.steps = steps
        c.save_config(path / 'settings.json', dict(steps=steps, gen_length=args.gen_length, block_length=args.block_length,
            temperature=TEMP, seed=args.seed, beam=BEAM, price=PRICE, num_shards=args.num_shards, methods=names))
        c.repair(path / f'gen_shard_{args.shard}_of_{args.num_shards}.jsonl')
        c.generate_run(args, path, rows, names, TEMP, engine)


def score(args, parts):
    from scripts.experiments.revision import judge, score_ppl
    todo = list(runs(args, parts))
    for _, path, rows, names in todo:  # fail on missing responses before loading the scorer
        c.load_frame(path, rows, names)
    pilot = [(path, rows, names) for _, path, rows, names in todo if path.name == 'pilot']
    score_ppl(args, [path for path, *_ in pilot])
    gc.collect()
    torch.cuda.empty_cache()
    judge(args, pilot)
    report(args, parts)


def baselines(frame):
    """One-pass and best-of-3 JOLT-token, both under the JOLT-token names that revision.matched expects."""
    drafts = frame[frame.family == 'token']
    names = drafts.delta.map(c.zurich)
    single = drafts.assign(method=names)[drafts.draft == 0]
    cost = drafts.groupby(['pid', 'delta'])[['forward_passes', 'gen_time']].sum().reset_index()
    best = drafts.assign(method=names).sort_values('draft').sort_values('green_score', ascending=False, kind='stable')
    best = best.drop_duplicates(['pid', 'delta']).drop(columns=['forward_passes', 'gen_time']).merge(cost, on=['pid', 'delta'])
    return {'one pass': single, 'best of 3': best}


def report(args, parts):
    from scripts.experiments.revision import detected, interval, judge_file, matched
    summary, contrasts = [], []
    for steps in STEPS:
        base = args.out / f'steps{steps}'
        thresholds = c.calibrated(c.load_frame(base / 'calibration', parts['calibration'], ['none']))
        frame = c.load_frame(base / 'pilot', parts['pilot'], methods(steps), args.ppl_model)
        ratings = {tuple(r['key']): r['value'] for r in c.read_jsonl(judge_file(args, base / 'pilot'))}
        frame['rating'] = [np.mean(v) if (v := ratings[key]) else np.nan for key in zip(frame.pid, frame.method)]
        frame['repeat4'] = frame.response_ids.map(c.repeat4)
        frame['hit'] = detected(frame, thresholds)
        plain = frame[frame.method == 'none'].set_index('pid').log_ppl
        token = baselines(frame)
        look_rows = frame[frame.method.isin(LOOKAHEADS)]
        groups = [('', frame[~frame.family.isin(['token'])])] + [(f' ({k})', v) for k, v in token.items()]
        for label, group in groups:
            for name, g in group.groupby('method', sort=False):
                summary.append(dict(steps=steps, method=name + label, n=len(g), **interval('tpr', g.hit),
                    **interval('dlog_ppl', g.set_index('pid').log_ppl - plain), green_score=g.green_score.mean(),
                    repeat4=g.repeat4.mean(), rating=g.rating.mean(), mean_tokens=g.n_tokens.mean(),
                    passes=g.forward_passes.mean(), seconds=g.gen_time.mean(),
                    steps_branched=g.get('frac_steps_branched', pd.Series(dtype=float)).mean(),
                    steps_changed=g.frac_steps_changed.mean()))
        names = [c.zurich(d) for d in TOKEN]
        for baseline, rows in token.items():
            data = pd.concat([look_rows, rows], ignore_index=True)
            for basis in ('hit', 'green_score'):
                for name in LOOKAHEADS:
                    r = matched(data.assign(hit=data[basis]), name, names, ['log_ppl', 'repeat4', 'rating'])
                    comparable = r['in_range'] and r['boot_in_range'] >= .95
                    wins = r['log_ppl_hi'] < 0 and r['repeat4_hi'] <= MARGINS['repeat4'] and r['rating_lo'] >= -MARGINS['rating']
                    verdict = ('not comparable' if not comparable else 'wins' if wins
                               else 'worse' if r['log_ppl_lo'] > 0 else 'unresolved')
                    contrasts.append(dict(steps=steps, baseline=baseline, matched_on='tpr' if basis == 'hit' else basis,
                                          verdict=verdict, method=r.pop('jolt'), matched_value=r.pop('tpr'), **r))
    for name, rows in (('summary', summary), ('lookahead_vs_token', contrasts)):
        table = pd.DataFrame(rows)
        table.to_csv(args.out / f'{name}.csv', index=False)
        print(f'\n== {name}\n{table.round(3).to_string(index=False)}', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('stage', choices=['generate', 'score', 'report'])
    c.add_options(parser)
    parser.add_argument('--out', type=Path, default=Path('runs/lookahead'))
    args = parser.parse_args()
    dict(generate=generate, score=score, report=report)[args.stage](args, c.splits(args))


if __name__ == '__main__':
    main()
