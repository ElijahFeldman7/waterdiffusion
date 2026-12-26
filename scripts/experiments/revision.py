"""Checks for the paper revision, and a fair search for where JOLT beats JOLT-token.

  rescore     saved responses at p < 0.01, with CIs, plus an exploratory screen (CPU)
  gsm8k       GSM8K with weaker, order-only and dgMARK settings
  core        held-out JOLT-token, random remasking, robustness texts, development sweeps
  lock        perplexity, then fix the settings used by the next stage
  followup    test runs of the locked settings, and attacks
  final       perplexity and judge ratings of the test runs, then the report
  dream       Dream-7B on 500 prompts that were not used to choose settings
  dream-post  Dream-7B perplexity and report
  report      every table whose data is complete (CPU)

JOLT vs. JOLT-token. The best setting under a cost limit is a noisy comparison: a small
change in cost can switch the baseline to a much weaker setting. Here both methods are
compared at equal TPR instead. JOLT-token's cost at JOLT's TPR is interpolated between
neighbouring strengths (what one gets by picking a strength at random per response).
The regimes are ones where the order channel should have more to work with: several
commits per step (50 and 100 steps) or more candidates per step (100-token blocks).
Settings are chosen on development prompts and compared once on test prompts.
Perplexity rewards repetition, so repetition and judge ratings are reported with it.
"""
import argparse
import gc
import json
import os
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import torch
from scipy import stats

from scripts.benchmark import load_prompts, stable_seed
from scripts.experiments import baseline_quality as bq
from scripts.experiments import common as c
from scripts.experiments import dream_run as dr
from scripts.experiments import order_benefit as ob
from scripts.experiments.heldout import DREAM, ParallelGenerator
from scripts.experiments.robustness import jolt as rob

TEMP = .5
P01 = 2.  # the green score is -log10(p)
GSM_NEW = [c.zurich(4), c.joint(4, .5), c.joint(4, 1), c.joint(0, 2), c.zurich(8), c.joint(2, 1),
           c.dgmark(1), c.dgmark(5)]
HELDOUT_NEW = [c.zurich(8)]
HELDOUT_JOLT = [c.joint(4, 1), c.joint(3, 2), c.joint(4, 2)]
RANDOM_NULL = c.zurich(0, True)
ROBUST_TOKEN = [c.zurich(d) for d in (8, 10, 12)]
ROBUST_DG = c.dgmark(5)
DREAM_METHODS = ['none', c.joint(6, 1), c.zurich(8), c.dgmark(5)]
DREAM_TEST = 500

ALL_JOLT = [c.joint(d, s) for d in (1, 2, 3, 4, 6) for s in (.5, 1, 2)]
REGIMES = {
    '50 steps': dict(steps=50, block=25, token=[c.zurich(d) for d in (1, 2, 3, 4, 5, 6, 8, 10)], jolt=ALL_JOLT,
                     test_seeds=(2, 3)),
    # The development sweep already exists. Seeds 0 and 1 of the test prompts were used before.
    '100 steps': dict(steps=100, block=25, token=ob.TOKEN, jolt=ob.JOLT, test_seeds=(2, 3)),
    '100-token blocks': dict(steps=300, block=100, token=[c.zurich(d) for d in (3, 4, 5, 6, 8)],
                             jolt=[c.joint(d, s) for d in (2, 3, 4) for s in (1, 2)], test_seeds=(2,)),
}
REGIME_CAL_SEEDS = (1, 2)
TARGET_TPR = (.9, .8)  # the first is the primary comparison
# JOLT "helps" if its perplexity is lower at equal TPR and nothing else is clearly worse.
MARGINS = dict(repeat4=.02, rating=.25)


# ---------------------------------------------------------------- statistics

def prompt_of(pid):
    return pid.split('#')[0]


def dg_p01(ratio, n):
    """One-sided binomial test of the parity match rate against 1/2."""
    n = np.asarray(n)
    return (n > 0) & (stats.binom.sf(np.rint(np.asarray(ratio) * n) - 1, np.maximum(n, 1), .5) < .01)


def detected(frame, thresholds=None):
    """Detection by each method's own detector, at p < 0.01 or at calibrated thresholds."""
    parity = frame.family == 'dgmark'
    if thresholds is None:
        return np.where(parity, dg_p01(frame.dg_score, frame.n_tokens), frame.green_score > P01).astype(float)
    return np.where(parity, frame.dg_score > thresholds['dg_score'],
                    frame.green_score > thresholds['green_score']).astype(float)


def pivot(frame, column):
    """Prompt-by-method means, so that seeds of one prompt stay together."""
    return frame.assign(prompt_id=frame.pid.map(prompt_of)).pivot_table(
        index='prompt_id', columns='method', values=column, aggfunc='mean', dropna=False)


def interval(prefix, values):
    return bq.interval(prefix, values)


def matched(frame, jolt, tokens, outcomes, draws=2000):
    """JOLT minus JOLT-token at JOLT's TPR, for each outcome, with paired bootstrap CIs."""
    tokens = sorted(tokens, key=lambda m: c.method(m)['delta'])
    names = [jolt] + tokens
    hit = pivot(frame, 'hit')[names].to_numpy(float)
    values = {k: pivot(frame, k)[names].to_numpy(float) for k in outcomes}

    def compare(index):
        tpr = hit[index].mean(0)
        # Detection rises with strength. Remove noise reversals, and break ties.
        curve = np.maximum.accumulate(tpr[1:]) + 1e-9 * np.arange(len(tokens))
        means = [np.nanmean(v[index], axis=0) for v in values.values()]
        return [m[0] - np.interp(tpr[0], curve, m[1:]) for m in means], curve[0] <= tpr[0] <= curve[-1]

    n = len(hit)
    point, inside = compare(np.arange(n))
    rng = np.random.default_rng(0)
    boot = [compare(rng.integers(n, size=n)) for _ in range(draws)]
    lo, hi = np.quantile([b[0] for b in boot], [.025, .975], axis=0)
    out = dict(jolt=jolt, tpr=hit[:, 0].mean(), in_range=bool(inside), boot_in_range=np.mean([b[1] for b in boot]))
    for i, key in enumerate(values):
        out.update({key: point[i], f'{key}_lo': lo[i], f'{key}_hi': hi[i]})
    return out


def show(args, name, records):
    table = pd.DataFrame(records)
    args.root.mkdir(parents=True, exist_ok=True)
    table.to_csv(args.root / f'{name}.csv', index=False)
    print(f'\n== {name}\n{table.round(3).to_string(index=False)}', flush=True)
    return table


# ---------------------------------------------------------------- prompts and saved runs

def llada_args(args):
    vars(args).update(model=c.MODEL, revision=ob.REVISION, ppl_model=c.PPL_MODEL, seed=0, steps=300, gen_length=300,
                      block_length=25, min_tokens=0, commit_policy='topk')
    return args


def prompts(args):
    everything = {r['pid']: r for r in load_prompts(10**9)}
    heldout = json.loads((args.heldout.parents[1] / 'splits.json').read_text())['test']
    order = ob.cohorts(args.followup / 'splits.json')
    unseeded = [r for r in order['test'] if '#' not in r['pid']]

    def seeded(rows, seeds):
        return [dict(r, pid=f"{r['prompt_id']}#{k}") for r in rows for k in seeds]

    return dict(gsm8k=bq.gsm8k(args), heldout=[everything[p] for p in heldout], dev=order['dev'],
                robust=rob.cohorts()[0],
                regimes={name: dict(calibration=seeded(order['dev'], REGIME_CAL_SEEDS),
                                    test=seeded(unseeded, r['test_seeds'])) for name, r in REGIMES.items()})


def regime_path(args, name):
    return args.root / 'regimes' / name.replace(' ', '_')


def reused(name):
    return name == '100 steps'


def regime_dev(args, name, parts):
    """Development and calibration folders with their prompts."""
    if reused(name):
        order = ob.cohorts(args.followup / 'splits.json')
        base = args.order / 'steps100'
        return base / 'dev', order['dev'], base / 'calibration', order['calibration']
    base = regime_path(args, name)
    return base / 'dev', parts['dev'], base / 'calibration', parts['regimes'][name]['calibration']


def grid(name):
    return ['none'] + REGIMES[name]['token'] + REGIMES[name]['jolt']


def score_ppl(args, paths):
    for path in paths:
        c.repair(path / f"ppl_{args.ppl_model.replace('/', '_')}.jsonl")
    c.ppl(args, paths)


def main_thresholds(args):
    rows = [r for f in sorted((args.baseline / 'calibration').glob('gen_shard_*.jsonl')) for r in c.iter_jsonl(f)]
    if not rows:
        raise FileNotFoundError(f'No calibration responses in {args.baseline}')
    return c.calibrated(pd.DataFrame(rows).drop_duplicates(['pid', 'method']))


# ---------------------------------------------------------------- generation

class RevisionGenerator(ParallelGenerator):
    """Adds beam-search dgMARK with stop tokens suppressed, as for the other 400-token methods."""

    def run(self, row, name, temperature, replay=None):
        if c.method(name)['family'] != 'dgmark' or not self.args.min_tokens:
            return super().run(row, name, temperature)
        model, vocab, mask = self.model, len(self.tokenizer.get_vocab()), self.mask
        steps, length_ = self.args.steps, self.args.gen_length
        start, minimum, stops = None, self.args.min_tokens, sorted(self.stops)

        def suppressed(x):
            logits = model(x).logits.float()
            logits[..., vocab:] = -torch.inf
            logits[..., mask] = -torch.inf
            logits[:, start:start + minimum, stops] = -torch.inf
            return SimpleNamespace(logits=logits)

        from watermarks.watermark import trim_response
        config = c.method(name)
        chat = self.tokenizer.apply_chat_template([{'role': 'user', 'content': row['prompt']}],
                                                  add_generation_prompt=True, tokenize=False)
        prompt = self.tokenizer(chat, return_tensors='pt')['input_ids'].to(self.device)
        start = prompt.shape[1]
        torch.manual_seed(stable_seed(self.args.seed, row['pid']))
        original, self.dg.model, self.passes = self.dg.model, suppressed, 0
        c.sync(self.device)
        begin = time.perf_counter()
        try:
            x = self.dg.generate_beam_search(prompt, steps=steps, gen_length=length_, block_length=self.args.block_length,
                                             temperature=temperature, remasking='low_confidence', beam_size=config['beam'])
        finally:
            self.dg.model = original
        c.sync(self.device)
        elapsed = time.perf_counter() - begin
        if (x[0, start:] == mask).any():
            raise RuntimeError(f"Incomplete generation: {row['pid']} {name}")
        ids = trim_response(x[0, start:], stops).tolist()
        return {**row, **config, 'method': name, 'temperature': temperature, 'prompt_len': start,
                'completion': self.tokenizer.decode(ids, skip_special_tokens=True), 'response_ids': ids,
                'gpu_name': self.gpu_name, 'gen_time': elapsed, 'forward_passes': self.passes,
                'frac_order_changed': None, 'frac_steps_changed': None, **self.detectors.score(ids, start)}


def make(args, engine, path, rows, methods, **options):
    """Run one job with its own decoder settings, which the generator reads on every call."""
    default = dict(steps=300, gen_length=300, block_length=25, min_tokens=0)
    vars(args).update({**default, **options})
    c.save_config(path / 'settings.json', dict(model=args.model, revision=args.revision, seed=args.seed, temperature=TEMP,
        **{**default, **options}, num_shards=args.num_shards, methods=methods, prompts=[r['pid'] for r in rows]))
    c.repair(path / f'gen_shard_{args.shard}_of_{args.num_shards}.jsonl')
    c.generate_run(args, path, rows, methods, TEMP, engine)


def generate_gsm8k(args, parts):
    make(args, RevisionGenerator(args), args.root / 'gsm8k', parts['gsm8k'], GSM_NEW)
    try:  # whichever shard finishes last writes the table
        report_gsm8k(args, parts)
    except (ValueError, FileNotFoundError) as error:
        print(f'GSM8K table not written yet: {error}', flush=True)


def generate_core(args, parts):
    engine = RevisionGenerator(args)
    make(args, engine, args.root / 'heldout', parts['heldout'], HELDOUT_NEW)
    make(args, engine, args.root / 'random', parts['dev'], [RANDOM_NULL])
    make(args, engine, args.root / 'robust', parts['robust']['eval'], ROBUST_TOKEN + [ROBUST_DG],
         steps=400, gen_length=400, min_tokens=400)
    for name, regime in REGIMES.items():
        if reused(name):
            continue
        base, options = regime_path(args, name), dict(steps=regime['steps'], block_length=regime['block'])
        make(args, engine, base / 'calibration', parts['regimes'][name]['calibration'], ['none'], **options)
        make(args, engine, base / 'dev', parts['dev'], grid(name), **options)


# ---------------------------------------------------------------- choosing settings

def regime_frame(args, path, rows, methods, thresholds, judged=False):
    frame = c.load_frame(path, rows, methods, args.ppl_model)
    frame = frame.assign(hit=detected(frame, thresholds), repeat4=frame.response_ids.map(c.repeat4))
    if judged:
        ratings = {tuple(r['key']): r['value'] for r in c.read_jsonl(judge_file(args, path))}
        frame['rating'] = [np.mean(v) if (v := ratings[key]) else np.nan for key in zip(frame.pid, frame.method)]
    return frame


def choose_regime(frame, name):
    """For each target TPR, the JOLT setting with the lowest cost relative to JOLT-token at equal TPR."""
    tokens, jolts = REGIMES[name]['token'], REGIMES[name]['jolt']
    screen = pd.DataFrame([matched(frame, m, tokens, ['log_ppl', 'repeat4'], draws=200) for m in jolts]).set_index('jolt')
    tpr = frame.groupby('method').hit.mean()
    curve = tpr[tokens]
    selections, methods = [], ['none']
    for target in TARGET_TPR:
        near = screen[(screen.tpr >= target) & (screen.tpr <= target + .07) & screen.in_range]
        if near.empty:  # nothing close enough: take the nearest setting
            near = screen.loc[[(screen.tpr - target).abs().idxmin()]]
        # Low perplexity from extra repetition is not an advantage.
        clean = near[near.repeat4 <= .01]
        best = (clean if len(clean) else near).log_ppl.idxmin()
        above = next((i for i, t in enumerate(tokens) if curve[t] >= tpr[best]), len(tokens) - 1)
        bracket = tokens[max(0, above - 2):above + 2]
        selections.append(dict(target=target, jolt=best, tokens=bracket, dev_tpr=float(tpr[best]),
                               dev_log_ppl_difference=float(screen.log_ppl[best])))
        methods += [best] + bracket
    return screen.reset_index(), dict(selections=selections, methods=list(dict.fromkeys(methods)))


def lock(args, parts):
    # Fail on missing generations before loading the 32B scorer.
    robust_rows = parts['robust']['eval']
    needed = [(args.root / 'heldout', parts['heldout'], HELDOUT_NEW), (args.root / 'random', parts['dev'], [RANDOM_NULL]),
              (args.root / 'robust', robust_rows, ROBUST_TOKEN + [ROBUST_DG])]
    for name in REGIMES:
        dev, rows, cal, cal_rows = regime_dev(args, name, parts)
        c.load_frame(cal, cal_rows, ['none'])
        needed.append((dev, rows, grid(name)))
    for path, rows, methods in needed:
        c.load_frame(path, rows, methods)
    score_ppl(args, [path for path, _, _ in needed if args.root in path.parents])

    for name in REGIMES:
        dev, rows, cal, cal_rows = regime_dev(args, name, parts)
        thresholds = c.calibrated(c.load_frame(cal, cal_rows, ['none']))
        frame = regime_frame(args, dev, rows, grid(name), thresholds)
        screen, choice = choose_regime(frame, name)
        base = regime_path(args, name)
        base.mkdir(parents=True, exist_ok=True)
        screen.to_csv(base / 'dev_screen.csv', index=False)
        c.save_config(base / 'lock.json', dict(thresholds=thresholds, **choice))
        print(f"\n{name}\n{pd.DataFrame(choice['selections']).round(3).to_string(index=False)}", flush=True)

    # Match JOLT-token to JOLT by perplexity alone, before any attack is run.
    ours = c.load_frame(args.robustness / 'eval', robust_rows, ['none', rob.JOLT], args.ppl_model)
    new = c.load_frame(args.root / 'robust', robust_rows, ROBUST_TOKEN + [ROBUST_DG], args.ppl_model)
    cost = pivot(pd.concat([ours, new]), 'log_ppl')
    cost = cost.sub(cost['none'], axis=0).mean()
    token = min(ROBUST_TOKEN, key=lambda m: abs(cost[m] - cost[rob.JOLT]))
    c.save_config(args.root / 'robust_lock.json', dict(token=token, dlog_ppl={k: float(v) for k, v in cost.items()}))
    print('\nRobustness: matched JOLT-token', token, cost.round(3).to_dict(), flush=True)
    for section in (report_heldout, report_random):
        section(args, parts)


# ---------------------------------------------------------------- tests, attacks and judging

def followup(args, parts):
    engine = RevisionGenerator(args)
    for name, regime in REGIMES.items():
        base = regime_path(args, name)
        make(args, engine, base / 'test', parts['regimes'][name]['test'], json.loads((base / 'lock.json').read_text())['methods'],
             steps=regime['steps'], block_length=regime['block'])
    tokenizer, detectors, device = engine.tokenizer, engine.detectors, engine.device
    engine.model = engine.dg = None
    del engine
    gc.collect()
    torch.cuda.empty_cache()

    token = json.loads((args.root / 'robust_lock.json').read_text())['token']
    evaluation, calibration = parts['robust']['eval'], parts['robust']['calibration']
    mine = {r['pid'] for r in evaluation[args.shard::args.num_shards]}
    cal = {r['pid'] for r in calibration[args.shard::args.num_shards]}
    frames = [('eval', c.load_frame(args.robustness / 'eval', evaluation, ['none']), mine),
              ('eval', c.load_frame(args.root / 'robust', evaluation, [token, ROBUST_DG]), mine),
              ('calibration', c.load_frame(args.robustness / 'calibration', calibration, ['none']), cal)]
    rows = [dict(r, split=split) for split, frame, keep in frames
            for r in frame[frame.pid.isin(keep)][['pid', 'method', 'response_ids', 'prompt_len']].to_dict('records')]
    if any(len(r['response_ids']) != max(rob.LENGTHS) for r in rows):
        raise RuntimeError('Robustness responses must have 400 tokens')
    attack = SimpleNamespace(root=args.root / 'robust', shard=args.shard, num_shards=args.num_shards, seed=0, batch_size=16)
    rob.attack_shard(attack, tokenizer, detectors, device, rows, rob.cohorts()[1])


def judge_file(args, path):
    return path / f"judge_{args.ppl_model.replace('/', '_')}.jsonl"


def judge(args, runs):
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tokenizer = model = None
    for path, rows, methods in runs:
        file = judge_file(args, path)
        c.repair(file)
        done = {tuple(r['key']) for r in c.read_jsonl(file)} if file.exists() else set()
        frame = c.load_frame(path, rows, methods)
        jobs = [((r.pid, r.method), bq.RUBRIC.format(prompt=r.prompt, a=r.completion)) for r in frame.itertuples()
                if (r.pid, r.method) not in done]
        jobs.sort(key=lambda j: len(j[1]))
        if jobs and model is None:
            tokenizer = AutoTokenizer.from_pretrained(args.ppl_model)
            tokenizer.padding_side = 'left'
            tokenizer.pad_token = tokenizer.pad_token or tokenizer.eos_token
            model = AutoModelForCausalLM.from_pretrained(args.ppl_model, torch_dtype=torch.bfloat16, device_map='auto').eval()
        with file.open('a') as handle:
            for i in range(0, len(jobs), args.batch_size):
                batch = jobs[i:i + args.batch_size]
                chats = [tokenizer.apply_chat_template([{'role': 'user', 'content': t}], tokenize=False,
                                                       add_generation_prompt=True) for _, t in batch]
                inputs = tokenizer(chats, add_special_tokens=False, padding=True, return_tensors='pt').to(model.device)
                with torch.no_grad():
                    out = model.generate(**inputs, do_sample=False, temperature=None, top_p=None, top_k=None,
                                         max_new_tokens=40, pad_token_id=tokenizer.pad_token_id)
                replies = tokenizer.batch_decode(out[:, inputs.input_ids.shape[1]:], skip_special_tokens=True)
                for (key, _), reply in zip(batch, replies):
                    handle.write(json.dumps(dict(key=key, value=bq.read_reply('rubric', reply), reply=reply)) + '\n')
                handle.flush()
                print(f'judge {path.parent.name}: {min(i + args.batch_size, len(jobs))}/{len(jobs)}', flush=True)


def final(args, parts):
    runs = [(regime_path(args, name) / 'test', parts['regimes'][name]['test'],
             json.loads((regime_path(args, name) / 'lock.json').read_text())['methods']) for name in REGIMES]
    for run in runs:
        c.load_frame(*run)
    score_ppl(args, [path for path, _, _ in runs])
    gc.collect()
    torch.cuda.empty_cache()
    judge(args, runs)


# ---------------------------------------------------------------- reports

def report_gsm8k(args, parts):
    rows = parts['gsm8k']
    frame = pd.concat([c.load_frame(args.baseline / 'gsm8k', rows, ['none'] + bq.MAIN),
                       c.load_frame(args.root / 'gsm8k', rows, GSM_NEW)], ignore_index=True)
    thresholds = main_thresholds(args)
    answers = frame.completion.map(bq.final_number)
    frame['ok'] = [float(a is not None and abs(a - float(g)) < 1e-6) for a, g in zip(answers, frame.gold)]
    frame['hit'], frame['calibrated'] = detected(frame), detected(frame, thresholds)
    frame['marked'] = frame.completion.str.contains('####').astype(float)
    ok, records = pivot(frame, 'ok'), []
    for name in ['none', c.zurich(4), c.joint(4, .5), c.joint(4, 1), c.joint(4, 2), c.joint(0, 2), c.joint(2, 1),
                 c.zurich(8), c.zurich(12), c.dgmark(1), c.dgmark(5), bq.KGW]:
        g = frame[frame.method == name]
        records.append(dict(method=name, n=len(g), **interval('accuracy', ok[name]), **interval('change', ok[name] - ok['none']),
                            tpr_p01=g.hit.mean(), tpr_calibrated=g.calibrated.mean(),
                            mean_tokens=g.n_tokens.mean(), has_final_answer=g.marked.mean()))
    show(args, 'gsm8k', records)
    # Same token bias, with and without the order channel.
    show(args, 'gsm8k_order_effect', [dict(contrast=f'{m} minus {c.zurich(4)}', **interval('accuracy', ok[m] - ok[c.zurich(4)]))
                                      for m in (c.joint(4, .5), c.joint(4, 1), c.joint(4, 2))]
         + [dict(contrast=f"{c.joint(0, 2)} minus none", **interval('accuracy', ok[c.joint(0, 2)] - ok['none']))])
    # Accuracy at equal detection. Points outside JOLT-token's range are extrapolations: in_range is False.
    show(args, 'gsm8k_matched', [matched(frame, m, [c.zurich(d) for d in (4, 8, 12)], ['ok'])
                                 for m in (c.joint(2, 1), c.joint(4, .5), c.joint(4, 1), c.joint(4, 2), c.dgmark(1), c.dgmark(5))])


def report_heldout(args, parts):
    rows = parts['heldout']
    frame = pd.concat([c.load_frame(args.heldout, rows, ['none', c.zurich(5)] + HELDOUT_JOLT + [c.dgmark(b) for b in (1, 3, 5)],
                                    args.ppl_model),
                       c.load_frame(args.root / 'heldout', rows, HELDOUT_NEW, args.ppl_model)], ignore_index=True)
    old = pd.read_csv(args.heldout / 'summary.csv').set_index('method').threshold
    thresholds = dict(green_score=old[c.zurich(5)], dg_score=old[c.dgmark(5)])
    frame['hit'], frame['p01'] = detected(frame, thresholds), detected(frame)
    hit, p01, ppl = (pivot(frame, k) for k in ('hit', 'p01', 'log_ppl'))
    show(args, 'heldout', [dict(method=m, **interval('tpr', hit[m]), **interval('tpr_p01', p01[m]),
                                **interval('dlog_ppl', ppl[m] - ppl['none'])) for m in hit])
    token = HELDOUT_NEW[0]
    show(args, 'heldout_contrasts', [dict(contrast=f'{m} minus {token}', **interval('tpr', hit[m] - hit[token]),
        **interval('tpr_p01', p01[m] - p01[token]), **interval('log_ppl', ppl[m] - ppl[token]))
        for m in HELDOUT_JOLT + [c.dgmark(5)]])


def report_random(args, parts):
    frame = pd.concat([c.load_frame(args.baseline / 'key0', parts['dev'], ['none', bq.KGW_OLD, bq.KGW], args.ppl_model),
                       c.load_frame(args.root / 'random', parts['dev'], [RANDOM_NULL], args.ppl_model)])
    ppl = pivot(frame, 'log_ppl')
    show(args, 'random_remasking', [dict(quantity='Random order alone', **interval('dlog_ppl', ppl[RANDOM_NULL] - ppl['none']))]
         + [dict(quantity=f'{m} vs. {ref}', **interval('dlog_ppl', ppl[m] - ppl[base])) for m in (bq.KGW_OLD, bq.KGW)
            for ref, base in (('confidence order', 'none'), ('random order', RANDOM_NULL))])


def report_regimes(args, parts):
    records, summaries = [], []
    for name in REGIMES:
        base = regime_path(args, name)
        choice = json.loads((base / 'lock.json').read_text())
        frame = regime_frame(args, base / 'test', parts['regimes'][name]['test'], choice['methods'], choice['thresholds'], judged=True)
        frame['p01'] = detected(frame)
        ppl = pivot(frame, 'log_ppl')
        for m, g in frame.groupby('method'):
            summaries.append(dict(regime=name, method=m, n=len(g), **interval('tpr', pivot(frame, 'hit')[m]), tpr_p01=g.p01.mean(),
                                  **interval('dlog_ppl', ppl[m] - ppl['none']), repeat4=g.repeat4.mean(), rating=g.rating.mean(),
                                  unrated=int(g.rating.isna().sum()), mean_tokens=g.n_tokens.mean()))
        for i, s in enumerate(choice['selections']):
            r = matched(frame, s['jolt'], s['tokens'], ['log_ppl', 'repeat4', 'rating'])
            no_worse = r['repeat4_hi'] <= MARGINS['repeat4'] and r['rating_lo'] >= -MARGINS['rating']
            if not r['in_range'] or r['boot_in_range'] < .95:
                verdict = 'not comparable'
            elif r['log_ppl_hi'] < 0 and no_worse:
                verdict = 'JOLT better'
            elif r['log_ppl_lo'] > 0:
                verdict = 'JOLT worse'
            else:
                verdict = 'unresolved'
            records.append(dict(regime=name, target=s['target'], role='primary' if i == 0 else 'secondary', verdict=verdict, **r))
    show(args, 'regimes_summary', summaries)
    show(args, 'jolt_vs_token', records)


def report_robust(args, parts):
    token = json.loads((args.root / 'robust_lock.json').read_text())['token']
    new, old = (pd.DataFrame(r for f in sorted((root / 'attacks').glob('shard_*.jsonl')) for r in c.iter_jsonl(f))
                for root in (args.root / 'robust', args.robustness))
    per_text = len(rob.LENGTHS) * (1 + len(rob.REWRITES)) + len(rob.EDITS) * len(rob.RATIOS) * rob.DRAWS
    n = len(parts['robust']['eval'])
    expected = 3 * n * per_text + len(parts['robust']['calibration']) * len(rob.LENGTHS)
    if len(new) != expected:
        raise ValueError(f'Incomplete attacks: {len(new)}/{expected}')
    ours = old[(old.split == 'eval') & (old.method == rob.JOLT)]
    if len(ours) != n * per_text:
        raise ValueError(f'Incomplete JOLT attacks in {args.robustness}')
    cal = new[new.split == 'calibration'].groupby('length')
    limits = {k: cal[k].apply(c.threshold) for k in ('green_score', 'dg_score', 'dg_robust_score')}
    data = pd.concat([new[new.split == 'eval'], ours], ignore_index=True)
    # dgMARK is reported with its standard detector and with its edit-robust one.
    detectors = [('JOLT', rob.JOLT, 'green_score'), ('JOLT-token', token, 'green_score'),
                 ('dgMARK B=5', ROBUST_DG, 'dg_score'), ('dgMARK B=5 (robust detector)', ROBUST_DG, 'dg_robust_score')]
    records, contrasts = [], []
    for (attack, length, ratio), group in data.groupby(['attack', 'length', 'ratio']):
        hits = {}
        for label, name, column in detectors:
            limit = limits[column][length]
            g, null = group[group.method == name], group[group.method == 'none']
            hits[label] = (g[column] > limit).astype(float).groupby(g.pid).mean()
            p01 = (g[column] > P01).mean() if column == 'green_score' else (
                dg_p01(g.dg_score, g.n_tokens).mean() if column == 'dg_score' else np.nan)
            records.append(dict(attack=attack, length=length, ratio=ratio, method=label, **interval('tpr', hits[label]),
                                fpr=(null[column] > limit).mean(), tpr_p01=p01, pairs_kept=g.pairs_kept.mean()))
        contrasts += [dict(attack=attack, length=length, ratio=ratio, contrast=f'JOLT minus {k}', **interval('tpr', hits['JOLT'] - v))
                      for k, v in hits.items() if k != 'JOLT']
    show(args, 'robustness', records)
    show(args, 'robustness_contrasts', contrasts)


# ---------------------------------------------------------------- Dream

def dream_args(args):
    vars(args).update(model=DREAM, revision=dr.REVISION, ppl_model=c.PPL_MODEL, seed=0, steps=dr.LENGTH, gen_length=dr.LENGTH,
                      block_length=dr.BLOCK, min_tokens=dr.MIN_TOKENS, block_dream=True, long_comparison=True, commit_policy='topk')
    args.root = args.root / 'dream'  # Dream has its own checkpoint file
    return args


def dream_prompts():
    """Test prompts exclude the 100 that chose the settings. Calibration uses the rest, with two new seeds."""
    used = dr.cohorts()
    known = {r['prompt'] for part in used.values() for r in part}
    fresh = {r['prompt']: r for r in load_prompts(10**9) if r['source'] == '5-1_alpacafarm.jsonl' and r['prompt'] not in known}
    fresh = sorted(fresh.values(), key=lambda r: stable_seed('dream-revision-v1', r['pid']))
    extra = DREAM_TEST - len(used['calibration'])
    test, rest = used['calibration'] + fresh[:extra], fresh[extra:] + used['eval']
    return dict(test=test, calibration=[dict(r, pid=f"{r['pid']}#{k}") for r in rest for k in (1, 2)])


def dream(args):
    parts, options = dream_prompts(), dict(min_tokens=dr.MIN_TOKENS)
    engine = dr.DreamGenerator(args)
    make(args, engine, args.root / 'test', parts['test'], DREAM_METHODS, **options)
    make(args, engine, args.root / 'calibration', parts['calibration'], ['none'], **options)


def report_dream(args, _=None):
    parts = dream_prompts()
    null = c.load_frame(args.root / 'calibration', parts['calibration'], ['none'])
    frame = c.load_frame(args.root / 'test', parts['test'], DREAM_METHODS, args.ppl_model)
    frame['p01'] = detected(frame)
    p01, summary = pivot(frame, 'p01'), c.summarize(frame, null)
    summary['tpr_p01'] = summary.method.map(p01.mean())
    summary['fpr_p01_dg'] = dg_p01(*(frame[frame.method == 'none'][k] for k in ('dg_score', 'n_tokens'))).mean()
    summary['repeat4'] = summary.method.map(frame.groupby('method').repeat4.mean())
    show(args, 'dream', summary[['method', 'n', 'tpr', 'tpr_lo', 'tpr_hi', 'tpr_p01', 'fpr', 'fpr_p01_dg', 'dlog_ppl', 'dlog_lo',
                                 'dlog_hi', 'repeat4', 'mean_tokens', 'gen_time_s']])
    ours = DREAM_METHODS[1]
    show(args, 'dream_contrasts', [dict(c.paired_comparison(frame, null, ours, m), **interval('tpr_p01', p01[ours] - p01[m]))
                                   for m in DREAM_METHODS[2:]])


# ---------------------------------------------------------------- saved responses

def saved_runs(args):
    seen = set()
    for base in args.search:
        for folder in sorted({f.parent for f in base.rglob('gen_shard_*.jsonl')}):
            real = folder.resolve()
            if real in seen or args.root.resolve() in real.parents:
                continue
            seen.add(real)
            keep = ('pid', 'method', 'family', 'temperature', 'green_score', 'dg_score', 'n_tokens', 'response_ids', 'source')
            rows = [{k: r.get(k) for k in keep} for f in sorted(folder.glob('gen_shard_*.jsonl')) for r in c.iter_jsonl(f)]
            frame = pd.DataFrame(rows)
            if frame.empty or frame[['green_score', 'dg_score', 'n_tokens', 'family']].isna().any(axis=None):
                continue  # runs from before the shared detector
            frame = frame.drop_duplicates(['pid', 'method'], keep='last')
            if 'none' in set(frame.method) and frame.method.nunique() > 1:
                yield folder, frame


def rescore(args, _=None):
    """Item 0: p < 0.01 needs no calibration set, so it shows which rankings depend on one."""
    records, flips = [], []
    for folder, frame in saved_runs(args):
        frame['hit'] = detected(frame)
        hit, null = pivot(frame, 'hit'), frame[frame.method == 'none']
        old = pd.Series(dtype=float)
        for file in (folder / 'summary.csv', folder.parent / f'{folder.name}_summary.csv', folder.parent / 'summary.csv'):
            if file.exists():
                table = pd.read_csv(file)
                if {'method', 'tpr'} <= set(table) and not table.method.duplicated().any():
                    old = table.set_index('method').tpr
                break
        fpr = dict(green=(null.green_score > P01).mean(), parity=dg_p01(null.dg_score, null.n_tokens).mean())
        for m, g in frame.groupby('method'):
            if m != 'none':
                records.append(dict(run=str(folder), method=m, n=len(g), **interval('tpr_p01', hit[m]),
                    fpr_p01=fpr['parity' if g.family.iloc[0] == 'dgmark' else 'green'], tpr_calibrated=old.get(m, np.nan)))
        ours = [m for m in hit if m.startswith('joint')]
        for a in ours:
            for b in [m for m in hit if m != 'none' and not m.startswith(('joint', 'order')) and pd.notna(old.get(m, np.nan))]:
                if pd.notna(old.get(a, np.nan)) and (old[a] - old[b]) * (hit[a].mean() - hit[b].mean()) < 0:
                    both = hit[[a, b]].dropna()
                    flips.append(dict(run=str(folder), jolt=a, other=b, calibrated_difference=old[a] - old[b],
                                      **interval('p01_difference', both[a] - both[b])))
    args.root.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(records).to_csv(args.root / 'rescored_p01.csv', index=False)
    pd.DataFrame(flips).to_csv(args.root / 'rescored_flips.csv', index=False)
    print(f'Rescored {len(records)} settings: {args.root}/rescored_p01.csv')
    print(f'{len(flips)} JOLT comparisons change direction: {args.root}/rescored_flips.csv')
    if records:
        print(pd.DataFrame(records).groupby('run')[['fpr_p01']].agg(['min', 'max']).round(3).to_string())
    screen(args)


def screen(args):
    """Exploratory: JOLT minus JOLT-token at equal TPR in the development sweeps, by prefix length and task."""
    vocab = json.loads((args.baseline / 'vocab.json').read_text())['size']
    records = []
    for label, folder in (('T=0.5, 300 steps', args.followup / 'quality/dev/T0.5'), ('Greedy, 300 steps', args.followup / 'quality/dev/T0'),
                          ('T=0.5, 100 steps', args.order / 'steps100/dev')):
        file = folder / f"ppl_{c.PPL_MODEL.replace('/', '_')}.jsonl"
        if not file.exists():
            print(f'Screen: no scored responses in {folder}')
            continue
        frame = pd.DataFrame(r for f in sorted(folder.glob('gen_shard_*.jsonl')) for r in c.iter_jsonl(f))
        frame = frame.drop_duplicates(['pid', 'method'], keep='last')
        frame = frame[frame.method.map(lambda m: c.method(m)['family'] == 'joint' or
                                       (c.method(m)['family'] == 'zurich' and c.method(m)['remasking'] != 'random'))]
        frame = frame.merge(pd.DataFrame(c.read_jsonl(file)).drop_duplicates(['pid', 'method'], keep='last'), on=['pid', 'method'])
        frame['repeat4'] = frame.response_ids.map(c.repeat4)
        tokens, jolts = ([m for m in frame.method.unique() if c.method(m)['family'] == k] for k in ('zurich', 'joint'))
        views = []
        for size in (50, 100, 200, None):
            ids = [r[:size] for r in frame.response_ids]
            views.append((f'first {size} tokens' if size else 'full response',
                          frame.assign(hit=(bq.green_scores(ids, [bq.KEYS[0]], vocab)[0] > P01).astype(float))))
        views += [(ob.TASKS.get(s, s), views[-1][1][views[-1][1].source == s]) for s in sorted(frame.source.unique())]
        for view, data in views:
            records += [dict(regime=label, view=view, **matched(data, m, tokens, ['log_ppl', 'repeat4'], draws=500)) for m in jolts]
    if not records:
        return
    table = pd.DataFrame(records)
    table.to_csv(args.root / 'screen_jolt_vs_token.csv', index=False)
    usable = table[table.in_range & table.tpr.between(.3, .97)]
    print('\nScreen at equal TPR (many comparisons, so only a guide). Negative cost favours JOLT.')
    print(usable.groupby(['regime', 'view'], sort=False).agg(settings=('jolt', 'size'), median_cost=('log_ppl', 'median'),
          median_repeat=('repeat4', 'median'), clearly_cheaper=('log_ppl_hi', lambda v: int((v < 0).sum())),
          clearly_costlier=('log_ppl_lo', lambda v: int((v > 0).sum()))).round(3).to_string())


# ---------------------------------------------------------------- entry point

def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('stage', choices=['rescore', 'gsm8k', 'core', 'lock', 'followup', 'final', 'dream', 'dream-post', 'report'])
    parser.add_argument('--root', type=Path, default=Path('runs/revision'))
    parser.add_argument('--followup', type=Path, default=Path('runs/followup'))
    parser.add_argument('--baseline', type=Path, default=Path('runs/baseline_quality'))
    parser.add_argument('--order', type=Path, default=Path('runs/order_benefit'))
    parser.add_argument('--robustness', type=Path, default=Path('runs/robustness_jolt'))
    parser.add_argument('--heldout', type=Path, default=Path('runs/heldout/llada-300-topk/test/T0.5'))
    parser.add_argument('--gsm8k', type=Path, default=Path('data/gsm8k_test.jsonl'))
    parser.add_argument('--gsm8k-size', type=int, default=400)
    parser.add_argument('--search', type=Path, nargs='+', default=[Path('runs')], help='Folders to rescore')
    parser.add_argument('--shard', type=int, default=int(os.environ.get('SLURM_ARRAY_TASK_ID', 0)))
    parser.add_argument('--num-shards', type=int, default=8)
    parser.add_argument('--batch-size', type=int, default=4, help='Perplexity and judge batch size')
    args = parser.parse_args()
    if not 0 <= args.shard < args.num_shards:
        parser.error('Invalid shard')
    if args.stage == 'rescore':
        return rescore(args)
    if args.stage == 'dream':
        return dream(dream_args(args))
    if args.stage == 'dream-post':
        args = dream_args(args)
        parts = dream_prompts()
        c.load_frame(args.root / 'calibration', parts['calibration'], ['none'])
        c.load_frame(args.root / 'test', parts['test'], DREAM_METHODS)
        score_ppl(args, [args.root / 'test'])
        return report_dream(args)
    parts = prompts(llada_args(args))
    stages = dict(gsm8k=generate_gsm8k, core=generate_core, lock=lock, followup=followup, final=final)
    if args.stage in stages:
        stages[args.stage](args, parts)
        if args.stage != 'final':
            return
        for section in (report_regimes, report_robust):
            section(args, parts)
        return
    for section in (report_gsm8k, report_heldout, report_random, report_regimes, report_robust, report_dream):
        try:
            section(dream_args(argparse.Namespace(**vars(args))) if section is report_dream else args, parts)
        except (ValueError, FileNotFoundError) as error:
            print(f"\n== {section.__name__.removeprefix('report_')}: not ready ({error})", flush=True)


if __name__ == '__main__':
    main()
