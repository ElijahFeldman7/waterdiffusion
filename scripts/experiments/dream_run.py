"""Compact Figure 2 sweep for Dream-7B on AlpacaFarm (T=0.5, 300 tokens, 300 steps).

Earlier Dream runs used the native full-sequence schedule, which commits stop
tokens early: unwatermarked responses averaged 10 tokens and about half had no
scorable pair. This run fills 25-token blocks from left to right, as for LLaDA,
and suppresses stop tokens for the first MIN_TOKENS positions, as in the
384-step QA run. Every response therefore has at least MIN_TOKENS tokens, and
detection is also reported on equal-length prefixes, so TPR differences cannot
come from response length.
"""
import argparse
import json
import os
from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import torch

from scripts.benchmark import load_prompts, stable_seed
from scripts.experiments import common as c
from scripts.experiments.heldout import DREAM, ParallelGenerator

REVISION = 'cafd9f3a3442d87c6d976a6f2c9d039e46a421be'
TEMP = 0.5
LENGTH = 300
BLOCK = 25
MIN_TOKENS = 150
EVAL_SIZE = 100
CAL_SIZE = 400
PILOT_PER_SHARD = 4
PREFIXES = (50, 100, 150)
BUDGETS = (.05, .1, .2, .3, .5)
GRID = {
    'JOLT-token': [c.zurich(d) for d in (1, 2, 3, 4, 5, 6, 8, 12)],
    'JOLT': [c.joint(d, s) for d in (1, 2, 3, 4, 6) for s in (1, 2)],
    'DLM-KGW': [c.zurich(d, True) for d in (2, 3, 4, 5, 6)],
    'dgMARK': [c.dgmark(b) for b in (1, 3, 5)],
}
METHODS = ['none'] + sum(GRID.values(), [])
LABELS = {name: label for label, names in GRID.items() for name in names}
PILOT = ['none', c.zurich(12), c.zurich(6, True), c.joint(6, 2), c.dgmark()]


def cohorts():
    """Disjoint AlpacaFarm prompts, fixed by a hash and independent of the shard."""
    unique = {}
    for row in load_prompts(10**9):
        if row['source'] == '5-1_alpacafarm.jsonl':
            unique.setdefault(row['prompt'], row)
    rows = sorted(unique.values(), key=lambda r: stable_seed('dream-sweep-v1', r['pid']))
    need = EVAL_SIZE + CAL_SIZE
    if len(rows) < need:
        raise ValueError(f'Need {need} AlpacaFarm prompts, found {len(rows)}')
    return dict(eval=rows[:EVAL_SIZE], calibration=rows[EVAL_SIZE:need])


class DreamLogits:
    """Expose Dream through the LLaDA call signature used by the dgMARK code.

    Logits are aligned with their positions, stop tokens are suppressed and the
    temperature is applied here. Calling dgMARK at temperature 1 then samples the
    same proposals and ranks the same confidences as the shared Dream decoder.
    """

    def __init__(self, model, start, vocab_size, mask_id, stop_ids, min_tokens, temperature):
        self.model, self.start, self.vocab_size, self.mask_id = model, start, vocab_size, mask_id
        self.stop_ids, self.min_tokens, self.temperature = list(stop_ids), min_tokens, temperature

    def __call__(self, x):
        raw = self.model(x, 'full', None).logits.float()
        logits = torch.cat((raw[:, :1], raw[:, :-1]), dim=1)
        logits[..., self.vocab_size:] = -torch.inf
        logits[..., self.mask_id] = -torch.inf
        logits[:, self.start:self.start + self.min_tokens, self.stop_ids] = -torch.inf
        return SimpleNamespace(logits=logits / self.temperature)


def repeat4(ids):
    grams = list(zip(ids, ids[1:], ids[2:], ids[3:]))
    return 1 - len(set(grams)) / len(grams) if grams else 0.


class DreamGenerator(ParallelGenerator):
    def __init__(self, args):
        super().__init__(args)
        # The upstream detector defaults to LLaDA's end-of-text id.
        self.detectors.parity.eot_token_id = self.tokenizer.eos_token_id

    def run(self, row, name, temperature, replay=None):
        record = (self.run_dgmark(row, name, temperature) if c.method(name)['family'] == 'dgmark'
                  else super().run(row, name, temperature))
        ids = record['response_ids']
        if len(ids) < self.args.min_tokens:
            raise RuntimeError(f"{row['pid']} {name}: {len(ids)} tokens despite stop suppression")
        record['repeat4'] = repeat4(ids)
        for size in PREFIXES:
            scores = self.detectors.score(ids[:size], record['prompt_len'])
            for key in ('green_score', 'dg_score'):
                record[f'{key}_{size}'] = scores[key]
        return record

    def run_dgmark(self, row, name, temperature):
        """The authors' 1/3/5-beam decoder, which needs one commit per step."""
        import time
        from watermarks.watermark import trim_response
        config = c.method(name)
        prompt = self.tokenizer.apply_chat_template([{'role': 'user', 'content': row['prompt']}],
                                                    add_generation_prompt=True, return_tensors='pt').to(self.device)
        length = prompt.shape[1]
        stops = sorted(self.stops)
        self.dg.mask_id = self.mask
        self.dg.model = DreamLogits(self.model, length, len(self.tokenizer.get_vocab()), self.mask,
                                    stops, self.args.min_tokens, temperature)
        torch.manual_seed(stable_seed(self.args.seed, row['pid']))
        self.passes = 0
        c.sync(self.device)
        begin = time.perf_counter()
        x = self.dg.generate_beam_search(prompt, steps=self.args.steps, gen_length=self.args.gen_length,
                                         block_length=self.args.block_length, temperature=1.,
                                         remasking='low_confidence', beam_size=config['beam'])
        c.sync(self.device)
        elapsed = time.perf_counter() - begin
        if (x[0, length:] == self.mask).any():
            raise RuntimeError(f"Incomplete generation: {row['pid']} {name}")
        ids = trim_response(x[0, length:], stops).tolist()
        completion = self.tokenizer.decode(ids, skip_special_tokens=True)
        return {**row, **config, 'method': name, 'temperature': temperature, 'prompt_len': length,
                'completion': completion, 'response_ids': ids,
                'observed_tokens': len(self.tokenizer.encode(completion, add_special_tokens=False)),
                'gpu_name': self.gpu_name, 'gen_time': elapsed, 'forward_passes': self.passes,
                'forward_passes_per_token': self.passes / len(ids) if ids else None,
                'frac_order_changed': None, 'frac_steps_changed': None, **self.detectors.score(ids, length)}


def repair(path):
    """Drop a final line cut short by preemption, so that a requeued job resumes."""
    if not path.exists():
        return
    data = path.read_bytes()
    if data and not data.endswith(b'\n'):
        with path.open('r+b') as handle:
            handle.truncate(data.rfind(b'\n') + 1)


def pilot(args, engine, rows):
    """Compare decoders and stop before the sweep if generation is broken."""
    rows = rows[args.shard::args.num_shards][:PILOT_PER_SHARD]
    out = args.root / 'pilot' / f'shard_{args.shard}.json'
    if out.exists():
        return
    records = []
    chosen = args.block_dream, args.min_tokens
    for label, block, minimum in (('native', False, 0), ('blocks', True, 0)):
        args.block_dream, args.min_tokens = block, minimum
        records += [dict(engine.run(row, 'none', TEMP), decoder=label) for row in rows]
    args.block_dream, args.min_tokens = chosen
    records += [dict(engine.run(row, name, TEMP), decoder='blocks+min') for row in rows for name in PILOT]
    frame = pd.DataFrame(records)
    stats = frame.groupby(['decoder', 'method'])[
        ['n_tokens', 'n_scored_green', 'green_rate', 'dg_match_rate', 'repeat4']].mean()
    print(stats.round(3).to_string(), flush=True)
    main_runs = stats.loc['blocks+min']
    # These check the implementation. They do not compare the methods.
    problems = []
    if main_runs.repeat4['none'] > .5:
        problems.append('unwatermarked text is mostly repeated 4-grams')
    if main_runs.green_rate[c.zurich(12)] < main_runs.green_rate['none'] + .1:
        problems.append('delta=12 does not raise the green rate')
    if main_runs.dg_match_rate[c.dgmark()] < .55:
        problems.append('dgMARK does not raise the parity match rate')
    if problems:
        raise RuntimeError('Pilot failed: ' + '; '.join(problems))
    c.write_json(out, records)


def at_length(frame, size):
    if size == 'full':
        return frame
    return frame.assign(green_score=frame[f'green_score_{size}'], dg_score=frame[f'dg_score_{size}'])


def frontier(group):
    group = group.sort_values(['dlog_ppl', 'tpr'], ascending=[True, False])
    return group[group.tpr > group.tpr.cummax().shift(fill_value=-1)]


def plot(tables, path):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    styles = {'JOLT-token': ('#2675ad', 'o', '-'), 'JOLT': ('#d87924', 'D', '-'),
              'DLM-KGW': ('#777777', 's', '--'), 'dgMARK': ('#8458a5', '^', '')}
    plt.rcParams.update({'font.size': 8, 'axes.spines.top': False, 'axes.spines.right': False,
                         'pdf.fonttype': 42, 'legend.fontsize': 7, 'lines.markersize': 4})
    fig, axes = plt.subplots(1, len(tables), figsize=(6.4, 2.8), sharey=True, layout='constrained')
    for ax, (title, table) in zip(axes, tables.items()):
        for label, (color, marker, line) in styles.items():
            group = table[table.label == label]
            if line:
                ax.scatter(group.dlog_ppl, 100 * group.tpr, color=color, marker=marker, s=15, alpha=.25)
                group = frontier(group)
            ax.plot(group.dlog_ppl, 100 * group.tpr, color=color, marker=marker, ls=line or 'none', lw=1, label=label)
        ax.axvline(0, color='.65', lw=.7)
        ax.set(title=title, xlabel=r'$\Delta \log(\mathrm{PPL})$', ylim=(0, 105))
    axes[0].set_ylabel('TPR at 1% calibration FPR (%)')
    fig.legend(*axes[0].get_legend_handles_labels(), loc='outside lower center', ncol=4, frameon=False)
    fig.savefig(path, bbox_inches='tight', pad_inches=.05)
    plt.close(fig)


def report(root, frame, null):
    tables, budgets = {}, []
    for size in (*PREFIXES, 'full'):
        data, calibration = at_length(frame, size), at_length(null, size)
        table = c.summarize(data, calibration)
        table.insert(0, 'tokens', size)
        table.insert(1, 'label', table.method.map(LABELS))
        tables[size] = table
        # Best tested setting of each method within a quality budget. Settings are
        # chosen and compared on the same prompts, so these contrasts are exploratory.
        for budget in BUDGETS:
            within = table[table.label.notna() & (table.dlog_ppl <= budget)]
            best = {label: g.sort_values(['tpr', 'dlog_ppl'], ascending=[False, True]).method.iloc[0]
                    for label, g in within.groupby('label')}
            for label, name in best.items():
                row = table[table.method == name].iloc[0]
                item = dict(tokens=size, budget=budget, label=label, method=name, tpr=row.tpr, dlog_ppl=row.dlog_ppl)
                if label != 'JOLT' and 'JOLT' in best:
                    pair = c.paired_comparison(data, calibration, best['JOLT'], name)
                    item.update({f'jolt_minus_{k}': pair[k] for k in
                                 ('tpr_difference', 'tpr_lo', 'tpr_hi', 'quality_difference', 'quality_lo', 'quality_hi')})
                budgets.append(item)
    summary = tables['full']
    extra = frame.groupby('method').agg(repeat4=('repeat4', 'mean'), median_tokens=('n_tokens', 'median'),
                                        mean_pairs=('n_scored_green', 'mean'))
    # Threshold-free check of calibration: the green score is -log10 of a binomial p-value.
    extra['green_p01_rate'] = (frame.green_score > 2).groupby(frame.method).mean()
    summary = summary.merge(extra, left_on='method', right_index=True)
    summary.to_csv(root / 'summary.csv', index=False)
    pd.concat([tables[s] for s in PREFIXES]).to_csv(root / 'prefix.csv', index=False)
    pd.DataFrame(budgets).to_csv(root / 'budgets.csv', index=False)
    plot({'(a) First 100 tokens': tables[100], '(b) Full response': tables['full']}, root / 'detection_quality.pdf')
    print(summary[['label', 'method', 'tpr', 'fpr', 'dlog_ppl', 'mean_tokens', 'repeat4', 'green_p01_rate']]
          .round(3).to_string(index=False))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('stage', choices=['generate', 'post'])
    parser.add_argument('--root', type=Path, default=Path('runs/dream_alpaca_sweep'))
    parser.add_argument('--shard', type=int, default=int(os.environ.get('SLURM_ARRAY_TASK_ID', 0)))
    parser.add_argument('--num-shards', type=int, default=4)
    parser.add_argument('--batch-size', type=int, default=2, help='Perplexity scoring batch size')
    args = parser.parse_args()
    if not 0 <= args.shard < args.num_shards:
        parser.error('Invalid shard')
    vars(args).update(model=DREAM, revision=REVISION, ppl_model=c.PPL_MODEL, seed=0, steps=LENGTH, gen_length=LENGTH,
                      block_length=BLOCK, min_tokens=MIN_TOKENS, block_dream=True, long_comparison=True,
                      commit_policy='topk')
    parts = cohorts()
    c.save_config(args.root / 'settings.json', dict(
        model=DREAM, revision=REVISION, ppl_model=args.ppl_model, seed=args.seed, temperature=TEMP, steps=LENGTH,
        gen_length=LENGTH, block_length=BLOCK, min_tokens=MIN_TOKENS, num_shards=args.num_shards, grid=GRID,
        prefixes=list(PREFIXES), splits={k: [r['pid'] for r in v] for k, v in parts.items()}))
    runs = [(args.root / 'eval', parts['eval'], METHODS), (args.root / 'calibration', parts['calibration'], ['none'])]
    if args.stage == 'generate':
        engine = DreamGenerator(args)
        pilot(args, engine, parts['calibration'])
        for path, rows, methods in runs:
            repair(path / f'gen_shard_{args.shard}_of_{args.num_shards}.jsonl')
            c.generate_run(args, path, rows, methods, TEMP, engine)
        return
    path, rows, methods = runs[0]
    c.load_frame(path, rows, methods)
    null = c.load_frame(*runs[1])
    repair(path / f"ppl_{args.ppl_model.replace('/', '_')}.jsonl")
    c.ppl(args, [path])
    report(args.root, c.load_frame(path, rows, methods, args.ppl_model), null)


if __name__ == '__main__':
    main()
