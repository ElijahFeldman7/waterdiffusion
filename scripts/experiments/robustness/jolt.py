"""Robustness of JOLT on LLaDA-8B (T=0.5): local edits and rewriting by length.

(a) Deletion, random substitution and context-aware substitution of 10-50% of
    the words in 300-token responses.
(b) Original, back-translated and paraphrased text at 100, 200, 300 and 400
    tokens. The attacker rewrites a text of that length and the detector scores
    everything the attacker returns.

Each response has 400 tokens, so every length uses the same prompts. Detection
thresholds come from clean unwatermarked text of the original length and are
not refitted per attack, since a detector does not know which attack was used.
The same attacks on unwatermarked text give the FPR of each condition.
"""
import argparse
import gc
import json
import os
import re
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from scripts.benchmark import load_prompts, stable_seed
from scripts.experiments import common as c
from scripts.experiments.heldout import ParallelGenerator
from scripts.experiments.robustness.attacks import (
    INSTRUCTION_MODEL, MLM_MODEL, PARAPHRASE_PROMPT, ContextSubstitution, edit_vocabulary, local_edit,
)

REVISION = '08b83a6feb34df1a6011b80c3c00c7563e963b07'
# Highest green rate (0.505 on 500 held-out prompts) among the settings that
# cost about 0.3 log perplexity in the earlier 300-step sweeps.
JOLT = c.joint(10, 1)
METHODS = ['none', JOLT]
TEMP = 0.5
LENGTHS = (100, 200, 300, 400)
EDIT_LENGTH = 300
RATIOS = (10, 20, 30, 40, 50)
EDITS = ('deletion', 'substitution', 'context_substitution')
REWRITES = ('back_translation', 'paraphrase')
DRAWS = 3
EVAL_SIZE = 150
CAL_SIZE = 250
CAL_SEEDS = 2
TO_CHINESE = 'Translate the passage into Chinese. Return only the translation.\n\n'
TO_ENGLISH = 'Translate the passage into English. Return only the translation.\n\n'
FIELDS = ('split', 'pid', 'method', 'attack', 'length', 'ratio', 'draw')


def cohorts():
    """Disjoint QA prompts that ask for answers longer than 400 tokens."""
    rows = [r for r in load_prompts(10**9) if r['source'].startswith('2-')]
    rows = sorted({r['prompt']: r for r in rows}.values(), key=lambda r: stable_seed('robustness-v1', r['pid']))
    if len(rows) < EVAL_SIZE + CAL_SIZE or not all('within 300 words' in r['prompt'] for r in rows):
        raise ValueError('Unexpected QA prompts')
    vocabulary = edit_vocabulary(r['prompt'] for r in rows)
    for row in rows:
        row['prompt'] = row['prompt'].replace('within 300 words', 'in detail, in at least 400 words')
    # The generation seed depends on the pid, so a suffix gives a new sample.
    calibration = [dict(r, pid=f"{r['pid']}#{k}") for k in range(CAL_SEEDS)
                   for r in rows[EVAL_SIZE:EVAL_SIZE + CAL_SIZE]]
    return dict(eval=rows[:EVAL_SIZE], calibration=calibration), vocabulary


class Rewriter:
    """Greedy paraphrasing and English-Chinese-English translation with one model."""

    def __init__(self, device):
        from transformers import AutoModelForCausalLM, AutoTokenizer
        self.tokenizer = AutoTokenizer.from_pretrained(INSTRUCTION_MODEL, padding_side='left')
        dtype = torch.bfloat16 if device == 'cuda' else torch.float32
        self.model = AutoModelForCausalLM.from_pretrained(INSTRUCTION_MODEL, torch_dtype=dtype).to(device).eval()
        self.device = device

    @torch.no_grad()
    def ask(self, instruction, texts):
        chats = [self.tokenizer.apply_chat_template([{'role': 'user', 'content': instruction + t}], tokenize=False,
                                                    add_generation_prompt=True) for t in texts]
        inputs = self.tokenizer(chats, add_special_tokens=False, padding=True, return_tensors='pt').to(self.device)
        size = inputs.input_ids.shape[1]
        out = self.model.generate(**inputs, do_sample=False, max_new_tokens=2 * size)
        return [t.strip() for t in self.tokenizer.batch_decode(out[:, size:], skip_special_tokens=True)]

    def __call__(self, attack, texts):
        if attack == 'paraphrase':
            return self.ask(PARAPHRASE_PROMPT, texts)
        return self.ask(TO_ENGLISH, self.ask(TO_CHINESE, texts))


def substitute_in_context(text, ratio, rng, editor):
    """Replace exactly the requested share of words, or as many as WordNet covers."""
    spans = list(re.finditer(r'\S+', text))
    budget = int(np.floor(len(spans) * ratio / 100 + .5))
    order = [int(i) for i in rng.permutation(editor.eligible(spans))]
    edits = {}
    while order and len(edits) < budget:
        take = budget - len(edits)
        edits.update(editor(text, spans, order[:take]))
        order = order[take:]
    for i in sorted(edits, reverse=True):
        text = text[:spans[i].start()] + edits[i] + text[spans[i].end():]
    return text, len(edits)


def attack_shard(args, tokenizer, detectors, device, rows, vocabulary):
    """Score clean prefixes, local edits and rewrites. Resumes from its own output."""
    path = args.root / 'attacks' / f'shard_{args.shard}_of_{args.num_shards}.jsonl'
    path.parent.mkdir(parents=True, exist_ok=True)
    c.repair(path)
    done = {tuple(r[k] for k in FIELDS) for r in c.iter_jsonl(path)} if path.exists() else set()
    texts = {(r['pid'], r['method'], n): tokenizer.decode(r['response_ids'][:n], skip_special_tokens=True)
             for r in rows for n in LENGTHS}
    prompt_len = {r['pid']: r['prompt_len'] for r in rows}
    encoded = {}

    def record(handle, key, text, words=None, edited=None):
        _, pid, method, attack, length, _, _ = key
        source = pid, method, length
        if source not in encoded:
            encoded[source] = tokenizer.encode(texts[source], add_special_tokens=False)
        original, ids = encoded[source], tokenizer.encode(text, add_special_tokens=False)
        pairs = set(zip(original, original[1:]))
        # dgMARK's parity depends on the prompt length. The green score does not.
        score = detectors.score(ids, prompt_len[pid], robust=True)
        handle.write(json.dumps(dict(
            zip(FIELDS, key), green_score=score['green_score'], green_rate=score['green_rate'],
            dg_score=score['dg_score'], dg_robust_score=score['dg_robust_score'], n_scored=score['n_scored_green'], n_tokens=len(ids), length_ratio=len(ids) / len(original),
            pairs_kept=len(pairs & set(zip(ids, ids[1:]))) / len(pairs), words=words, edited=edited,
            chinese=bool(re.search('[\u4e00-\u9fff]', text)), text=text if attack in REWRITES else None)) + '\n')
        handle.flush()

    evaluation = [r for r in rows if r['split'] == 'eval']
    with path.open('a') as handle:
        for r in rows:
            for n in LENGTHS:
                key = r['split'], r['pid'], r['method'], 'original', n, 0, 0
                if key not in done:
                    record(handle, key, texts[r['pid'], r['method'], n])
        editor = None
        for i, r in enumerate(evaluation):
            text = texts[r['pid'], r['method'], EDIT_LENGTH]
            for attack in EDITS:
                for ratio in RATIOS:
                    for draw in range(DRAWS):
                        key = 'eval', r['pid'], r['method'], attack, EDIT_LENGTH, ratio, draw
                        if key in done:
                            continue
                        rng = np.random.default_rng(stable_seed(args.seed, r['pid'], attack, ratio, draw))
                        if attack == 'context_substitution':
                            editor = editor or ContextSubstitution(device, skip_original=True)
                            result, edited = substitute_in_context(text, ratio, rng, editor)
                        else:
                            result, _, edited = local_edit(text, attack, ratio, rng, vocabulary)
                        record(handle, key, result, len(text.split()), edited)
            print(f'edits: {i + 1}/{len(evaluation)}', flush=True)
        del editor
        rewriter = None
        for attack in REWRITES:
            for n in LENGTHS:
                keys = [('eval', r['pid'], r['method'], attack, n, 0, 0) for r in evaluation]
                keys = [k for k in keys if k not in done]
                for start in range(0, len(keys), args.batch_size):
                    batch = keys[start:start + args.batch_size]
                    rewriter = rewriter or Rewriter(device)
                    for key, text in zip(batch, rewriter(attack, [texts[k[1], k[2], n] for k in batch])):
                        record(handle, key, text)
                print(f'{attack}: {n} tokens done', flush=True)


def run(args, parts, vocabulary):
    engine = ParallelGenerator(args)
    rows = []
    for split, methods in (('eval', METHODS), ('calibration', ['none'])):
        path = args.root / split
        file = path / f'gen_shard_{args.shard}_of_{args.num_shards}.jsonl'
        c.repair(file)
        c.generate_run(args, path, parts[split], methods, TEMP, engine)
        rows += [dict(r, split=split) for r in c.read_jsonl(file)]
        if any(len(r['response_ids']) != max(LENGTHS) for r in rows):
            raise RuntimeError('Response is not 400 tokens long despite stop suppression')
        if split == 'eval':
            frame = pd.DataFrame(rows)
            stats = frame.assign(repeat4=frame.response_ids.map(c.repeat4)).groupby('method')[
                ['green_rate', 'n_scored_green', 'repeat4']].mean()
            print(stats.round(3).to_string(), flush=True)
            # Implementation checks before the attacks, not a test of the hypothesis.
            if stats.repeat4['none'] > .5 or stats.green_rate[JOLT] < stats.green_rate['none'] + .1:
                raise RuntimeError('Generation is degenerate or the watermark is missing')
    tokenizer, detectors, device = engine.tokenizer, engine.detectors, engine.device
    # Free LLaDA before loading the attack models.
    engine.model = engine.dg = None
    del engine
    gc.collect()
    torch.cuda.empty_cache()
    attack_shard(args, tokenizer, detectors, device, rows, vocabulary)


def report(args, parts):
    data = pd.DataFrame(r for f in sorted((args.root / 'attacks').glob('shard_*.jsonl')) for r in c.iter_jsonl(f))
    per_text = len(LENGTHS) * (1 + len(REWRITES)) + len(EDITS) * len(RATIOS) * DRAWS
    expected = len(parts['eval']) * len(METHODS) * per_text + len(parts['calibration']) * len(LENGTHS)
    if len(data) != expected:
        raise ValueError(f'Incomplete attacks: {len(data)}/{expected}')
    thresholds = data[data.split == 'calibration'].groupby('length').green_score.apply(c.threshold)
    evaluation = data[data.split == 'eval'].copy()
    evaluation['hit'] = (evaluation.green_score > evaluation.length.map(thresholds)).astype(float)
    # The green score is -log10 of a binomial p-value, so 2 needs no calibration.
    evaluation['hit_p01'] = (evaluation.green_score > 2).astype(float)
    records = []
    for (attack, length, ratio), group in evaluation.groupby(['attack', 'length', 'ratio']):
        marked, null = group[group.method == JOLT], group[group.method == 'none']
        # Average the edit draws first: prompts are the independent unit.
        hits = marked.groupby('pid').hit.mean()
        lo, hi = c.ci(hits)
        records.append(dict(
            attack=attack, length=length, ratio=ratio, n_prompts=len(hits), threshold=thresholds[length],
            tpr=hits.mean(), tpr_lo=lo, tpr_hi=hi, fpr=null.hit.mean(), tpr_p01=marked.hit_p01.mean(),
            fpr_p01=null.hit_p01.mean(), green_rate=marked.green_rate.mean(), pairs_kept=marked.pairs_kept.mean(),
            realized_ratio=100 * marked.edited.sum() / marked.words.sum() if ratio else 0.,
            mean_tokens=marked.n_tokens.mean(), length_ratio=marked.length_ratio.mean(),
            chinese=marked.chinese.mean()))
    summary = pd.DataFrame(records)
    summary.to_csv(args.root / 'robustness.csv', index=False)
    print(summary[['attack', 'length', 'ratio', 'realized_ratio', 'tpr', 'fpr', 'tpr_p01', 'green_rate',
                   'pairs_kept', 'length_ratio']].round(3).to_string(index=False), flush=True)
    plot(summary, args.root / 'robustness.pdf')
    # Text quality of this operating point in the 400-token setting.
    path = args.root / 'eval'
    c.repair(path / f"ppl_{args.ppl_model.replace('/', '_')}.jsonl")
    c.load_frame(path, parts['eval'], METHODS)
    c.ppl(args, [path])
    frame = c.load_frame(path, parts['eval'], METHODS, args.ppl_model)
    quality = c.summarize(frame, c.load_frame(args.root / 'calibration', parts['calibration'], ['none']))
    repeats = frame.assign(repeat4=frame.response_ids.map(c.repeat4)).groupby('method').repeat4.mean()
    quality.assign(repeat4=quality.method.map(repeats)).to_csv(args.root / 'quality.csv', index=False)


def plot(summary, path):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.size': 8, 'axes.spines.top': False, 'axes.spines.right': False,
                         'pdf.fonttype': 42, 'legend.fontsize': 7, 'lines.markersize': 4})
    fig, axes = plt.subplots(1, 2, figsize=(6.4, 2.6), sharey=True, layout='constrained')
    panels = [
        (axes[0], 'realized_ratio', [('deletion', 'Deletion', '#2675ad', 'o'),
                                     ('substitution', 'Substitution', '#d87924', 'D'),
                                     ('context_substitution', 'Context-aware substitution', '#8458a5', '^')]),
        (axes[1], 'length', [('original', 'Original', '#2675ad', 'o'),
                             ('back_translation', 'Back-translation', '#d87924', 'D'),
                             ('paraphrase', 'Paraphrase', '#8458a5', '^')])]
    for ax, x, lines in panels:
        for attack, label, color, marker in lines:
            rows = summary[summary.attack == attack]
            if x == 'realized_ratio':
                rows = pd.concat([summary[(summary.attack == 'original') & (summary.length == EDIT_LENGTH)], rows])
            rows = rows.sort_values(x)
            ax.plot(rows[x], 100 * rows.tpr, color=color, marker=marker, lw=1, label=label)
            ax.fill_between(rows[x], 100 * rows.tpr_lo, 100 * rows.tpr_hi, color=color, alpha=.15, lw=0)
        ax.set_ylim(0, 105)
        ax.legend(frameon=False, loc='lower left' if x == 'realized_ratio' else 'lower right')
    axes[0].set(title='(a) Local edits', xlabel='Edited words (%)', ylabel='TPR at 1% calibration FPR (%)')
    axes[1].set(title='(b) Rewriting', xlabel='Tokens before the attack', xticks=LENGTHS)
    fig.savefig(path, bbox_inches='tight', pad_inches=.05)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('stage', choices=['run', 'report'])
    parser.add_argument('--root', type=Path, default=Path('runs/robustness_jolt'))
    parser.add_argument('--shard', type=int, default=int(os.environ.get('SLURM_ARRAY_TASK_ID', 0)))
    parser.add_argument('--num-shards', type=int, default=4)
    parser.add_argument('--batch-size', type=int, help='Rewriting (16) or perplexity (2) batch size')
    args = parser.parse_args()
    if not 0 <= args.shard < args.num_shards:
        parser.error('Invalid shard')
    size = max(LENGTHS)
    vars(args).update(model=c.MODEL, revision=REVISION, ppl_model=c.PPL_MODEL, seed=0, steps=size, gen_length=size,
                      block_length=25, min_tokens=size, commit_policy='topk',
                      batch_size=args.batch_size or (16 if args.stage == 'run' else 2))
    parts, vocabulary = cohorts()
    c.save_config(args.root / 'settings.json', dict(
        model=args.model, revision=REVISION, ppl_model=args.ppl_model, method=JOLT, temperature=TEMP, seed=args.seed,
        steps=size, gen_length=size, min_tokens=size, block_length=args.block_length, num_shards=args.num_shards,
        lengths=list(LENGTHS), edit_length=EDIT_LENGTH, ratios=list(RATIOS), edits=list(EDITS), draws=DRAWS,
        rewriter=INSTRUCTION_MODEL, context_model=MLM_MODEL,
        prompts=dict(paraphrase=PARAPHRASE_PROMPT, to_chinese=TO_CHINESE, to_english=TO_ENGLISH),
        splits={k: [r['pid'] for r in v] for k, v in parts.items()}))
    if args.stage == 'run':
        run(args, parts, vocabulary)
    else:
        report(args, parts)


if __name__ == '__main__':
    main()
