"""Does an easier green rule help the order channel more than it helps the token channel?

  generate   JOLT and JOLT-token under each rule on the 80 pilot prompts, and unwatermarked text (GPU)
  score      perplexity, then the report (GPU)
  report     tables only (CPU)

Rules:
  pair25    green depends on (previous token, token), gamma = 0.25. The current method.
  pair50    the same with gamma = 0.5.
  token50   a fixed keyed list, gamma = 0.5. Green depends on the token alone, so the order gain
            is exact. A fixed list is easier to learn, and its null green rate depends on the key.

Every rule has its own threshold, from 400 separate unwatermarked responses. The comparison is
JOLT minus JOLT-token under the same rule, at equal TPR and at equal mean detection score.
An improvement is lower perplexity (interval below zero) without more repetition.
This is a pilot on development prompts. A setting that wins still needs a test on unused prompts.
"""
import argparse
import math
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from scripts.experiments import common as c
from watermarks.watermark import JointWatermark

RULES = {'pair25': dict(gamma=.25), 'pair50': dict(gamma=.5), 'token50': dict(gamma=.5, unary=True)}
TOKEN = [c.zurich(d) for d in (2, 3, 4, 6, 8, 10)]
JOLT = [c.joint(d, s) for d in (2, 4, 6) for s in (.5, 1, 2)]
TEMP = .5


class TokenList:
    """Greenlist that ignores the context. Stop tokens are neutral, so that the key cannot change the length."""
    def __init__(self, base, vocab, gamma, stops):
        tokens = torch.arange(vocab, device=base.device)
        self.green = base.lookup(torch.zeros_like(tokens), tokens).float()
        self.green[[s for s in stops if s < vocab]] = gamma

    def lookup(self, context, tokens):
        context, tokens = torch.broadcast_tensors(context, tokens)
        return self.green[tokens]


class RuleWatermark(JointWatermark):
    def __init__(self, vocab, rule, stops=(), **options):
        super().__init__(vocab, gamma=RULES[rule]['gamma'], **options)
        if RULES[rule].get('unary'):
            self.greenlist = self.core.greenlist = TokenList(self.greenlist, vocab, self.gamma, stops)
            self.tilt = self.token_tilt  # picked up by decoding.tilted_logits

    def token_tilt(self, logits, temperature):
        """Same scale as the pair rule's own-color term, delta * T / 2."""
        output = logits.clone()
        output[..., :self.vocab_size] += self.delta * (temperature if temperature > 0 else 1.) / 2 * self.greenlist.green
        return output


class RuleDetectors:
    """Scores a response with the current rule. Unwatermarked text is scored with all of them."""
    def __init__(self, vocab, stops, device):
        self.rules = {r: RuleWatermark(vocab, r, stops, device=device) for r in RULES}
        self.current = None

    def one(self, rule, ids):
        result = self.rules[rule].detect_ids(torch.tensor(ids, dtype=torch.long))
        rate = result['green_rate']
        return dict(green_score=-math.log10(max(result['p_value'], np.finfo(float).tiny)),
                    green_rate=rate if np.isfinite(rate) else None)

    def score(self, ids, prompt_len):
        if self.current is None:
            return dict(n_tokens=len(ids), by_rule={r: self.one(r, ids) for r in RULES})
        return dict(n_tokens=len(ids), **self.one(self.current, ids))


class RuleGenerator(c.Generator):
    def __init__(self, args):
        super().__init__(args)
        self.vocab, self.rule = len(self.tokenizer.get_vocab()), None
        self.detectors = RuleDetectors(self.vocab, self.stops, self.device)

    def use(self, rule):
        self.rule = self.detectors.current = rule

    def watermark(self, spec):
        key = (self.rule, spec['delta'], spec['order'])
        if key not in self.watermarks:
            self.watermarks[key] = RuleWatermark(self.vocab, self.rule, self.stops, delta=key[1], order_strength=key[2],
                                                 device=self.device, mask_token_id=self.mask)
        return self.watermarks[key]


def runs(args, parts):
    """(folder, rule, prompts, methods) for every generation run."""
    pilot = parts['pilot']
    return [(args.out / 'none/calibration', None, parts['calibration'], ['none']),
            (args.out / 'none/pilot', None, pilot, ['none'])] + [
            (args.out / rule / 'pilot', rule, pilot, TOKEN + JOLT) for rule in RULES]


def generate(args, parts):
    engine = RuleGenerator(args)
    for path, rule, rows, methods in runs(args, parts):
        c.repair(path / f'gen_shard_{args.shard}_of_{args.num_shards}.jsonl')
        engine.use(rule)
        c.generate_run(args, path, rows, methods, TEMP, engine)


def score(args, parts):
    todo = runs(args, parts)
    for path, _, rows, methods in todo:  # fail on missing responses before loading the scorer
        c.load_frame(path, rows, methods)
    paths = [path for path, *_ in todo if path != args.out / 'none/calibration']
    for path in paths:
        c.repair(path / f"ppl_{args.ppl_model.replace('/', '_')}.jsonl")
    c.ppl(args, paths)
    report(args, parts)


def for_rule(frame, rule):
    """Unwatermarked rows with the scores of one rule."""
    scores = pd.DataFrame([r[rule] for r in frame.by_rule], index=frame.index)
    return frame.drop(columns='by_rule').assign(**scores)


def interval(values):
    return values.mean(), *c.ci(values)


def report(args, parts):
    # Imported here: only the report needs the matched comparison of the revision experiments.
    from scripts.experiments.revision import matched
    pilot = parts['pilot']
    null = c.load_frame(args.out / 'none/calibration', parts['calibration'], ['none'])
    base = c.load_frame(args.out / 'none/pilot', pilot, ['none'], args.ppl_model)
    summary, contrasts = [], []
    for rule in RULES:
        calibration = for_rule(null, rule)
        cut = c.threshold(calibration.green_score)
        frame = pd.concat([for_rule(base, rule), c.load_frame(args.out / rule / 'pilot', pilot, TOKEN + JOLT, args.ppl_model)],
                          ignore_index=True)
        frame['tpr'] = (frame.green_score > cut).astype(float)
        frame['repeat4'] = frame.response_ids.map(c.repeat4)
        ppl = frame.pivot(index='pid', columns='method', values='log_ppl')
        for name in ['none'] + TOKEN + JOLT:
            g = frame[frame.method == name]
            tpr, tpr_lo, tpr_hi = interval(g.tpr)
            cost, cost_lo, cost_hi = interval((ppl[name] - ppl['none']).dropna())
            summary.append(dict(rule=rule, method=name, n=len(g), tpr=tpr, tpr_lo=tpr_lo, tpr_hi=tpr_hi, dlog_ppl=cost,
                                dlog_lo=cost_lo, dlog_hi=cost_hi, score=g.green_score.mean(), green_rate=g.green_rate.mean(),
                                calibration_green_rate=calibration.green_rate.mean(), threshold=cut,
                                repeat4=g.repeat4.mean(), mean_tokens=g.n_tokens.mean(), steps_changed=g.frac_steps_changed.mean()))
        for basis in ('tpr', 'green_score'):
            data = frame.assign(hit=frame[basis])
            for name in JOLT:
                row = matched(data, name, TOKEN, ['log_ppl', 'repeat4'])
                row['matched_value'] = row.pop('tpr')
                contrasts.append(dict(rule=rule, matched_on=basis, **row))
    for name, rows in (('summary', summary), ('jolt_vs_token', contrasts)):
        table = pd.DataFrame(rows)
        table.to_csv(args.out / f'{name}.csv', index=False)
        print(f'\n== {name}\n{table.round(3).to_string(index=False)}', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('stage', choices=['generate', 'score', 'report'])
    c.add_options(parser)
    parser.add_argument('--out', type=Path, default=Path('runs/green_rules'))
    args = parser.parse_args()
    dict(generate=generate, score=score, report=report)[args.stage](args, c.splits(args))


if __name__ == '__main__':
    main()
