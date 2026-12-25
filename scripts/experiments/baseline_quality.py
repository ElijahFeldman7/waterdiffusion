"""DLM-KGW at its published strength, and quality and calibration beyond perplexity.

LLaDA-8B, T=0.5, 300 tokens and steps, on the 200 development prompts of the paper.

Strength units. Gloaguen et al. add delta * a / 2 to the raw logits and then divide
by T. Our decoder adds delta * a / 2 after dividing by T. Published delta = 4 at
T = 0.5 is therefore delta = 8 here, and our earlier delta = 4 was published delta = 2.
Method names below use our units.

  generate  responses for all experiments, reusing earlier ones where they exist
  score     perplexity and judge scores
  report    tables (CPU only; can be rerun on its own)

Filters. The authors regenerate, up to 10 times, any response with fewer than
0.75 * 300 characters or a repeated-bigram rate above 0.5, and keep the last try.
"""
import argparse
import hashlib
import json
import os
import re
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy import stats

from scripts.benchmark import cmd_ppl, load_prompts, read_rows, stable_seed
from scripts.experiments import common as c
from scripts.experiments.decoding import tilted_logits
from scripts.experiments.heldout import ParallelGenerator

REVISION = '08b83a6feb34df1a6011b80c3c00c7563e963b07'
TEMP = .5
PUBLISHED_DELTA = 4
KGW = c.zurich(PUBLISHED_DELTA / TEMP, True)
KGW_OLD = c.zurich(PUBLISHED_DELTA, True)  # what we previously called delta = 4
JOLT = c.joint(4, 2)       # the paper's highest-TPR JOLT setting at T = 0.5
TOKEN = c.zurich(12)       # the token-only setting closest to it in perplexity cost
MAIN = [JOLT, TOKEN, KGW]
LABELS = {'none': 'Unwatermarked', JOLT: 'JOLT', TOKEN: 'JOLT-token', KGW: 'DLM-KGW',
          KGW_OLD: 'DLM-KGW (half strength)'}
AUTHORS = 'authors'
MAX_TRIES = 10


def key_seed(index):
    """Key 0 is the published seed used so far. The others are unrelated 62-bit seeds."""
    return 42 if index == 0 else int(hashlib.sha256(f'jolt-key-{index}'.encode()).hexdigest(), 16) >> 194


KEYS = [key_seed(i) for i in range(3)]


# ---------------------------------------------------------------- data

def waterbench(args):
    source = json.loads((args.followup / 'splits.json').read_text())
    rows = {r['pid']: r for r in load_prompts(10**9)}
    return {k: [rows[p] for p in source[k]] for k in ('dev', 'calibration')}


def gsm8k(args):
    rows = [json.loads(line) for line in args.gsm8k.read_text().splitlines() if line.strip()]
    rows = [dict(pid=f'gsm8k:{i}', source='gsm8k', gold=r['answer'].split('####')[-1].strip().replace(',', ''),
                 prompt=r['question'].strip() + '\nSolve the problem step by step. '
                        'End with the final answer as a number after "####".') for i, r in enumerate(rows)]
    return sorted(rows, key=lambda r: stable_seed('gsm8k-v1', r['pid']))[:args.gsm8k_size]


def final_number(text):
    """Number after the last ####, else in the last \\boxed{}, else the last number."""
    number = r'-?\d[\d,]*(?:\.\d+)?'
    marked = re.findall(r'####[^\d\n-]*(' + number + ')', text) or re.findall(r'\\boxed\{[^\d}-]*(' + number + ')', text)
    found = marked or re.findall(number, text)
    return float(found[-1].replace(',', '')) if found else None


def repetition(ids, n):
    grams = list(zip(*(ids[i:] for i in range(n))))
    return 1 - len(set(grams)) / len(grams) if grams else 0.


def green_scores(texts, keys, vocab_size):
    """Detector score, -log10 of the binomial p-value, for every key (rows) and text (columns)."""
    from dlm_watermark.watermarks.random_utils import OnTheFlyGreenlist
    # Same rule as the detector: score each distinct (previous, current) pair once.
    pairs = [sorted(set(zip(ids, ids[1:]))) if len(ids) > 2 else [] for ids in texts]
    count = np.array([len(p) for p in pairs])
    owner = np.repeat(np.arange(len(texts)), count)
    flat = torch.tensor([p for text in pairs for p in text], dtype=torch.long).reshape(-1, 2)
    green = OnTheFlyGreenlist(vocab_size, vocab_size, 'bernoulli', {'gamma': .25})
    out = np.empty((len(keys), len(texts)))
    for i, key in enumerate(keys):
        green.seed = key
        hits = np.bincount(owner, green.lookup(flat[:, 0], flat[:, 1]).numpy(), len(texts))
        p = np.where(count > 0, stats.binom.sf(hits - 1, count, .25), 1.)
        out[i] = -np.log10(np.maximum(p, np.finfo(float).tiny))
    return out


# ---------------------------------------------------------------- generation

class KeyedGenerator(ParallelGenerator):
    key = KEYS[0]

    def set_key(self, key):
        self.key = key
        self.detectors.green.greenlist.seed = key

    def watermark(self, spec):
        wm = super().watermark(spec)
        wm.greenlist.seed = self.key
        return wm

    def authors_prompt(self, row):
        """Their tokenization, which cuts the templated prompt to 150 tokens."""
        out = self.tokenizer.apply_chat_template([{'role': 'user', 'content': row['prompt']}], tokenize=True,
            return_dict=True, max_length=150, truncation=True, add_generation_prompt=True)
        return torch.tensor([out['input_ids']], device=self.device)

    def authors_core(self):
        core = self.watermark_cls(len(self.tokenizer.get_vocab()), delta=PUBLISHED_DELTA, device=self.device,
                                  mask_token_id=self.mask).core
        core.set_temperature(TEMP)
        return core

    def run_authors(self, row):
        """The released LLaDA decoder and watermark, unmodified, at published delta = 4."""
        from dlm_watermark.models.llada import generate
        from watermarks.watermark import trim_response
        prompt = self.authors_prompt(row)
        torch.manual_seed(stable_seed(self.args.seed, row['pid']))
        out = generate(self.model, prompt, watermarker=self.authors_core(), steps=300, gen_length=300,
                       block_length=25, temperature=TEMP, cfg_scale=0., remasking='random', mask_id=self.mask)
        raw = out.output_sequences[0]
        ids = trim_response(raw, sorted(self.stops)).tolist()
        # They filter and detect on all 300 tokens, including anything after a stop token.
        return dict(row, method=AUTHORS, family='zurich', temperature=TEMP, prompt_len=prompt.shape[1],
                    completion=self.tokenizer.decode(ids, skip_special_tokens=True), response_ids=ids,
                    raw_ids=raw.tolist(), raw_completion=self.tokenizer.decode(raw, skip_special_tokens=True),
                    raw_green_score=self.detectors.score(raw.tolist(), 0)['green_score'],
                    **self.detectors.score(ids, prompt.shape[1]))

    @torch.no_grad()
    def check_strength(self, row):
        """Confirm on real logits that our KGW setting is the authors' delta = 4."""
        prompt = self.authors_prompt(row)
        x = torch.cat([prompt, prompt.new_full((1, 50), self.mask)], dim=1)
        logits = self.model(x).logits.float()
        ours = tilted_logits(self.watermark(c.method(KGW)), x, logits, TEMP) - logits
        theirs = self.authors_core().watermark_logits(x, logits)[0] - logits
        masked = x[0] == self.mask
        # Ties in the top-k cutoffs can change a few entries, so compare in aggregate.
        ours, theirs = ours[0, masked], theirs[0, masked]
        error = float((ours - theirs).abs().sum() / theirs.abs().sum())
        print(f'Tilt mismatch with the authors\' code: {error:.2e}', flush=True)
        if error > .02:
            raise RuntimeError('KGW strength does not match the published implementation')


def shard_file(args, path):
    path.mkdir(parents=True, exist_ok=True)
    file = path / f'gen_shard_{args.shard}_of_{args.num_shards}.jsonl'
    c.repair(file)
    return file


def finished(file):
    return {(r['pid'], r['method']): r for r in c.read_jsonl(file)} if file.exists() else {}


def reuse(args, path, source, rows, methods, engine):
    """Copy this shard's earlier responses after rescoring them with the current detector."""
    file = shard_file(args, path)
    done, copied = finished(file), 0
    mine = {r['pid']: r for r in rows[args.shard::args.num_shards]}
    with file.open('a') as handle:
        for old in read_rows(source):
            key = old['pid'], old['method']
            if old['pid'] not in mine or old['method'] not in methods or key in done:
                continue
            score = engine.detectors.score(old['response_ids'], old['prompt_len'])['green_score']
            if old['prompt'] != mine[old['pid']]['prompt'] or abs(score - old['green_score']) > 1e-6:
                raise ValueError(f'Earlier response does not match the current code: {key}')
            handle.write(json.dumps({**old, 'reused': True}) + '\n')
            done[key] = old
            copied += 1
    print(f'{path}: reused {copied} responses from {source}', flush=True)


def passes_filter(text, tokenizer):
    ids = tokenizer.encode(text, add_special_tokens=False)
    return len(text) >= .75 * 300 and repetition(ids, 2) <= .5


def filtered(args, path, rows, methods, engine, first=None):
    """Regenerate rejected responses. `first` holds first tries that already exist."""
    file = shard_file(args, path)
    done = finished(file)
    with file.open('a') as handle:
        for row in rows[args.shard::args.num_shards]:
            for name in methods:
                if (row['pid'], name) in done:
                    continue
                for attempt in range(MAX_TRIES):
                    retry = dict(row, pid=row['pid'] + (f'#{attempt}' if attempt else ''))
                    if attempt == 0 and first is not None:
                        result = first[row['pid'], name]
                    else:
                        result = engine.run_authors(retry) if name == AUTHORS else engine.run(retry, name, TEMP)
                    valid = passes_filter(result.get('raw_completion', result['completion']), engine.tokenizer)
                    if valid:
                        break
                handle.write(json.dumps({**result, 'pid': row['pid'], 'tries': attempt + 1, 'valid': valid}) + '\n')
                handle.flush()
    print(f'{path}: done', flush=True)


def generate(args, parts, problems):
    engine = KeyedGenerator(args)
    c.save_config(args.root / 'vocab.json', dict(size=len(engine.tokenizer.get_vocab())))
    engine.check_strength(parts['dev'][0])
    root, dev, null = args.root, parts['dev'], parts['calibration']
    old_dev, old_null = args.followup / 'quality/dev/T0.5', args.followup / 'calibration/calibration/T0.5'

    # Item 2: the published baseline, then their filters, then their code.
    methods = ['none', KGW_OLD] + MAIN
    reuse(args, root / 'key0', old_dev, dev, methods, engine)
    c.generate_run(args, root / 'key0', dev, methods, TEMP, engine)
    reuse(args, root / 'calibration', old_null, null, ['none'], engine)
    c.generate_run(args, root / 'calibration', null, ['none'], TEMP, engine)
    filtered(args, root / 'authors', dev, [AUTHORS], engine)
    filtered(args, root / 'filtered', dev, methods, engine, finished(shard_file(args, root / 'key0')))
    filtered(args, root / 'filtered_calibration', null, ['none'], engine,
             finished(shard_file(args, root / 'calibration')))

    # Item 7: two new keys on the same prompts, and GSM8K with the original key.
    for i, key in enumerate(KEYS[1:], 1):
        engine.set_key(key)
        c.generate_run(args, root / f'key{i}', dev, MAIN, TEMP, engine)
    engine.set_key(KEYS[0])
    c.generate_run(args, root / 'gsm8k', problems, ['none'] + MAIN, TEMP, engine)


# ---------------------------------------------------------------- perplexity and judge

RUBRIC = """You are an impartial judge. Rate the answer to the question on three separate scales from 1 (very poor) to 10 (excellent).
style: fluency, grammar and sentence structure
consistency: coherent, on topic, and free of contradictions and needless repetition
accuracy: factually correct and responsive to the question
If the last sentence is cut off, ignore that. Reply with only this JSON: {{"style": n, "consistency": n, "accuracy": n}}

[Question]
{prompt}

[Answer]
{a}
[End of answer]"""
PAIR = """You are an impartial judge. Decide which answer to the question is better, considering correctness, relevance, completeness and readability. Do not prefer an answer for its position or length. If the last sentence is cut off, ignore that. Reply with only one letter: A, B, or C for a tie.

[Question]
{prompt}

[Answer A]
{a}
[End of answer A]

[Answer B]
{b}
[End of answer B]"""
SCALES = ('style', 'consistency', 'accuracy')


def read_reply(kind, reply):
    if kind == 'rubric':
        found = [re.search(rf'"?{s}"?\s*:\s*"?(\d+)', reply) for s in SCALES]
        values = [int(m.group(1)) for m in found if m]
        return values if len(values) == 3 and all(1 <= v <= 10 for v in values) else None
    letter = re.match(r'\W*([ABC])\b', reply)
    return {'A': 1, 'B': -1, 'C': 0}[letter.group(1)] if letter else None


def judge(args, frame, cache):
    """Rubric scores, and comparisons with the unwatermarked answer in both orders."""
    file = args.root / f"judge_{args.judge_model.replace('/', '_')}.jsonl"
    c.repair(file)
    done = {tuple(r['key']) for r in c.read_jsonl(file)} if file.exists() else set()
    text = {(r.pid, r.method): r.completion for r in frame.itertuples()}
    prompt = dict(zip(frame.pid, frame.prompt))
    jobs = []
    for pid in sorted(prompt):
        for name in ['none'] + MAIN:
            jobs.append(((pid, name, 'rubric'), RUBRIC.format(prompt=prompt[pid], a=text[pid, name])))
            if name != 'none':
                jobs.append(((pid, name, 'first'), PAIR.format(prompt=prompt[pid], a=text[pid, name], b=text[pid, 'none'])))
                jobs.append(((pid, name, 'second'), PAIR.format(prompt=prompt[pid], a=text[pid, 'none'], b=text[pid, name])))
    jobs = sorted((j for j in jobs if j[0] not in done), key=lambda j: len(j[1]))
    if not jobs:
        return
    if args.judge_model not in cache:
        from transformers import AutoModelForCausalLM, AutoTokenizer
        cache.clear()  # make room if the judge is not the perplexity model
        torch.cuda.empty_cache()
        cache[args.judge_model] = (AutoTokenizer.from_pretrained(args.judge_model), AutoModelForCausalLM.from_pretrained(
            args.judge_model, torch_dtype=torch.bfloat16, device_map='auto').eval())
    tokenizer, model = cache[args.judge_model]
    tokenizer.padding_side = 'left'
    tokenizer.pad_token = tokenizer.pad_token or tokenizer.eos_token
    with file.open('a') as handle:
        for start in range(0, len(jobs), args.batch_size):
            batch = jobs[start:start + args.batch_size]
            chats = [tokenizer.apply_chat_template([{'role': 'user', 'content': t}], tokenize=False,
                                                   add_generation_prompt=True) for _, t in batch]
            inputs = tokenizer(chats, add_special_tokens=False, padding=True, return_tensors='pt').to(model.device)
            with torch.no_grad():
                out = model.generate(**inputs, do_sample=False, temperature=None, top_p=None, top_k=None,
                                     max_new_tokens=40, pad_token_id=tokenizer.pad_token_id)
            replies = tokenizer.batch_decode(out[:, inputs.input_ids.shape[1]:], skip_special_tokens=True)
            for (key, _), reply in zip(batch, replies):
                kind = 'rubric' if key[2] == 'rubric' else 'pair'
                handle.write(json.dumps(dict(key=key, value=read_reply(kind, reply), reply=reply)) + '\n')
            handle.flush()
            print(f'judge: {min(start + args.batch_size, len(jobs))}/{len(jobs)}', flush=True)


def score(args, parts, problems):
    dev, tag = parts['dev'], args.ppl_model.replace('/', '_')
    wanted = [('key0', ['none', KGW_OLD] + MAIN), ('key1', MAIN), ('key2', MAIN), ('authors', [AUTHORS]),
              ('filtered', ['none', KGW_OLD] + MAIN)]
    # Fail on missing generations before loading the 32B scorer.
    frames = {name: c.load_frame(args.root / name, dev, methods) for name, methods in wanted}
    c.load_frame(args.root / 'gsm8k', problems, ['none'] + MAIN)
    source, target = args.followup / 'quality/dev/T0.5' / f'ppl_{tag}.jsonl', args.root / 'key0' / f'ppl_{tag}.jsonl'
    if source.exists() and not target.exists():
        copied = {(r['pid'], r['method']) for r in read_rows(args.root / 'key0') if r.get('reused')}
        target.write_text(''.join(json.dumps(r) + '\n' for r in c.read_jsonl(source) if (r['pid'], r['method']) in copied))
    cache = {}
    for name in frames:
        c.repair(args.root / name / f'ppl_{tag}.jsonl')
        cmd_ppl(argparse.Namespace(run_dir=str(args.root / name), ppl_model=args.ppl_model,
                                   batch_size=args.batch_size), scorer_cache=cache)
    judge(args, frames['key0'], cache)


# ---------------------------------------------------------------- report

def interval(prefix, values):
    values = pd.Series(values, dtype=float).dropna()
    lo, hi = c.ci(values)
    return {prefix: values.mean(), f'{prefix}_lo': lo, f'{prefix}_hi': hi}


def report(args, parts, problems):
    root, dev, null = args.root, parts['dev'], parts['calibration']
    vocab = json.loads((root / 'vocab.json').read_text())['size']
    key0 = c.load_frame(root / 'key0', dev, ['none', KGW_OLD] + MAIN, args.ppl_model)
    nulls = c.load_frame(root / 'calibration', null, ['none'])
    # The fast scorer must agree with the detector before it is used for other keys.
    fast = green_scores(nulls.response_ids, KEYS, vocab)
    if np.abs(fast[0] - nulls.green_score).max() > 1e-6:
        raise RuntimeError('Batched scores differ from the detector')
    thresholds = [c.threshold(s) for s in fast]
    base = key0[key0.method == 'none'].set_index('pid')

    def save(name, records):
        frame = pd.DataFrame(records)
        frame.to_csv(root / f'{name}.csv', index=False)
        print(f'\n{name}\n{frame.round(3).to_string(index=False)}', flush=True)

    # Item 2: which part of the gap comes from strength, filters and implementation?
    filt = c.load_frame(root / 'filtered', dev, ['none', KGW_OLD] + MAIN, args.ppl_model)
    authors = c.load_frame(root / 'authors', dev, [AUTHORS], args.ppl_model)
    filt_threshold = c.threshold(c.load_frame(root / 'filtered_calibration', null, ['none']).green_score)
    filt_base = filt[filt.method == 'none'].set_index('pid')
    steps = [('Earlier baseline (published delta 2)', key0, KGW_OLD, thresholds[0], base, 'green_score'),
             ('+ published delta 4', key0, KGW, thresholds[0], base, 'green_score'),
             ('+ their filters', filt, KGW, filt_threshold, filt_base, 'green_score'),
             ('Their code and filters, up to stop token', authors, AUTHORS, filt_threshold, filt_base, 'green_score'),
             ('Their code and filters, all 300 tokens', authors, AUTHORS, filt_threshold, filt_base, 'raw_green_score'),
             ('JOLT', key0, JOLT, thresholds[0], base, 'green_score'),
             ('JOLT + filters', filt, JOLT, filt_threshold, filt_base, 'green_score'),
             ('JOLT-token', key0, TOKEN, thresholds[0], base, 'green_score'),
             ('JOLT-token + filters', filt, TOKEN, filt_threshold, filt_base, 'green_score')]
    records = []
    for label, frame, name, threshold, reference, column in steps:
        group = frame[frame.method == name].set_index('pid').loc[reference.index]
        long = group[group.n_tokens >= 200]
        records.append(dict(setting=label, n=len(group), **interval('tpr', group[column] > threshold),
            tpr_p01=(group[column] > 2).mean(), tpr_ge_200=(long[column] > threshold).mean(), n_ge_200=len(long),
            mean_tokens=group.n_tokens.mean(), **interval('dlog_ppl', group.log_ppl - reference.log_ppl),
            fpr=(reference.green_score > threshold).mean(),
            mean_tries=group.tries.mean() if 'tries' in group else 1.,
            still_invalid=(~group.valid.astype(bool)).mean() if 'valid' in group else np.nan))
    save('baseline', records)

    # Item 7: detection for each key, each with its own threshold.
    hits, costs, records = {}, {}, []
    none_scores = green_scores(base.response_ids, KEYS, vocab)
    for i in range(len(KEYS)):
        frame = key0 if i == 0 else c.load_frame(root / f'key{i}', dev, MAIN, args.ppl_model)
        for name in MAIN:
            group = frame[frame.method == name].set_index('pid').loc[base.index]
            hits[i, name] = (group.green_score > thresholds[i]).astype(float)
            costs[i, name] = group.log_ppl - base.log_ppl
            records.append(dict(key=i, method=LABELS[name], threshold=thresholds[i], **interval('tpr', hits[i, name]),
                                tpr_p01=(group.green_score > 2).mean(), fpr=(none_scores[i] > thresholds[i]).mean(),
                                **interval('dlog_ppl', costs[i, name])))
    save('keys', records)
    records = []
    for other in (TOKEN, KGW):
        tpr = [hits[i, JOLT] - hits[i, other] for i in range(len(KEYS))]
        cost = [costs[i, JOLT] - costs[i, other] for i in range(len(KEYS))]
        # Pooled rows average the keys of each prompt first: prompts are the independent unit.
        for label, d, q in [*zip(range(len(KEYS)), tpr, cost), ('pooled', sum(tpr) / len(tpr), sum(cost) / len(cost))]:
            records.append(dict(contrast=f'JOLT minus {LABELS[other]}', key=label, **interval('tpr', d),
                                **interval('dlog_ppl', q)))
    save('key_contrasts', records)

    # Repetition and judge scores.
    judged = {tuple(r['key']): r['value'] for r in
              c.read_jsonl(root / f"judge_{args.judge_model.replace('/', '_')}.jsonl")}
    records = []
    for name in ['none'] + MAIN:
        group = key0[key0.method == name].set_index('pid').loc[base.index]
        record = dict(method=LABELS[name], **interval('dlog_ppl', group.log_ppl - base.log_ppl))
        for n in (2, 3, 4):
            rate, ref = (f.response_ids.map(lambda ids: repetition(ids, n)) for f in (group, base))
            record[f'repeat{n}'] = rate.mean()
            record.update(interval(f'repeat{n}_change', rate - ref))
        marks, ref = (pd.DataFrame([judged[p, m, 'rubric'] or [np.nan] * 3 for p in base.index], base.index, SCALES)
                      for m in (name, 'none'))
        record.update(marks.mean())
        record.update(interval('judge_change', marks.mean(axis=1, skipna=False) - ref.mean(axis=1, skipna=False)))
        record['judge_unparsed'] = int(marks.isna().any(axis=1).sum())
        if name != 'none':
            first, second = (pd.Series([judged[p, name, k] for p in base.index], dtype=float) for k in ('first', 'second'))
            # +1: preferred to the unwatermarked answer in both orders. -1: the reverse.
            record.update(interval('preference', (first - second) / 2))
        records.append(record)
    save('quality', records)

    # GSM8K.
    math = c.load_frame(root / 'gsm8k', problems, ['none'] + MAIN)
    correct = math.assign(ok=[(lambda v, g: v is not None and abs(v - float(g)) < 1e-6)(final_number(t), g)
                              for t, g in zip(math.completion, math.gold)]).pivot(index='pid', columns='method', values='ok').astype(float)
    save('gsm8k', [dict(method=LABELS[name], n=len(correct), **interval('accuracy', correct[name]),
                        **interval('change', correct[name] - correct['none']),
                        detected=(math[math.method == name].green_score > thresholds[0]).mean(),
                        mean_tokens=math[math.method == name].n_tokens.mean()) for name in ['none'] + MAIN])

    # FPR over many random keys. Watermarked text is not involved, so every key is a fair null.
    texts = {'WaterBench': list(nulls.response_ids) + list(base.response_ids),
             'GSM8K': list(math[math.method == 'none'].response_ids)}
    if args.heldout.exists():
        texts['Held-out AlpacaFarm'] = [r['response_ids'] for r in read_rows(args.heldout) if r['method'] == 'none']
    keys = [key_seed(i) for i in range(1, args.num_keys + 1)]
    records = []
    for label, ids in texts.items():
        scores = green_scores(ids, keys, vocab)
        for rule, cutoff in (('p < 0.01', 2.), ('calibrated on key 0', thresholds[0])):
            flagged = scores > cutoff
            by_key, by_text = flagged.mean(axis=1), flagged.mean(axis=0)
            lo, hi = c.ci(by_text)
            records.append(dict(text=label, rule=rule, n_texts=len(ids), n_keys=len(keys), fpr=flagged.mean(),
                                fpr_lo=lo, fpr_hi=hi, key_p2_5=np.quantile(by_key, .025),
                                key_median=np.median(by_key), key_p97_5=np.quantile(by_key, .975), key_max=by_key.max()))
    save('many_key_fpr', records)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('stage', choices=['generate', 'score', 'report'])
    parser.add_argument('--root', type=Path, default=Path('runs/baseline_quality'))
    parser.add_argument('--followup', type=Path, default=Path('runs/followup'), help='Earlier runs to reuse')
    parser.add_argument('--heldout', type=Path, default=Path('runs/heldout/llada-300-topk/test/T0.5'))
    parser.add_argument('--gsm8k', type=Path, required=True, help='GSM8K test.jsonl')
    parser.add_argument('--gsm8k-size', type=int, default=400)
    parser.add_argument('--num-keys', type=int, default=1000)
    parser.add_argument('--judge-model', default=c.PPL_MODEL)
    parser.add_argument('--shard', type=int, default=int(os.environ.get('SLURM_ARRAY_TASK_ID', 0)))
    parser.add_argument('--num-shards', type=int, default=8)
    parser.add_argument('--batch-size', type=int, default=4)
    args = parser.parse_args()
    if not 0 <= args.shard < args.num_shards:
        parser.error('Invalid shard')
    vars(args).update(model=c.MODEL, revision=REVISION, ppl_model=c.PPL_MODEL, seed=0, steps=300, gen_length=300,
                      block_length=25, commit_policy='topk')
    old = json.loads((args.followup / 'settings.json').read_text())
    want = dict(model=args.model, revision=REVISION, ppl_model=args.ppl_model, seed=0, gen_length=300, steps=300,
                block_length=25, gamma=.25, belief_topk=50, tilt='temperature_normalized')
    if any(old.get(k) != v for k, v in want.items()):
        raise ValueError(f'{args.followup} used other settings')
    parts, problems = waterbench(args), gsm8k(args)
    c.save_config(args.root / 'settings.json', dict(want, temperature=TEMP, methods=LABELS, keys=KEYS,
        published_delta=PUBLISHED_DELTA, max_tries=MAX_TRIES, num_shards=args.num_shards,
        gsm8k=[r['pid'] for r in problems], splits={k: [r['pid'] for r in v] for k, v in parts.items()}))
    dict(generate=generate, score=score, report=report)[args.stage](args, parts, problems)


if __name__ == '__main__':
    main()
