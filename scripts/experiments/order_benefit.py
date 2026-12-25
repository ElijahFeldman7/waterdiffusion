"""When does the order channel beat confidence remasking alone? LLaDA-8B, T=0.5, 100 and 300 steps.

  sweep   unwatermarked calibration responses and the development grid
  lock    score the grid, then fix thresholds and one setting per method and cost target
  test    run the locked settings on test prompts
  report  paired JOLT minus JOLT-token contrasts and the remasking controls

Test prompts are the 400 earlier calibration prompts plus 5 unused ones. They cover
all three tasks and played no part in choosing settings. Each is run with two seeds,
and intervals resample prompts, not responses. Thresholds come from separate
unwatermarked responses to the development prompts, which have the same task mix.
"""
import argparse
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd

from scripts.benchmark import load_prompts, read_rows
from scripts.experiments import common as c
from scripts.experiments.heldout import ParallelGenerator

REVISION = '08b83a6feb34df1a6011b80c3c00c7563e963b07'
TEMP = .5
STEPS = (100, 300)
TARGETS = (.05, .10, .25, None)  # None: highest TPR at any cost
MAX_EXTRA_REPEAT = .05
CAL_SEEDS = (1, 2, 3, 4)  # seed 0 is the development run
TEST_SEEDS = (0, 1)
TOKEN = [c.zurich(d) for d in (1, 2, 3, 4, 5, 6, 7, 8, 10, 12)]
JOLT = [c.joint(d, s) for d in (1, 2, 3, 4, 6) for s in (.5, 1, 2)]
DEV = ['none'] + TOKEN + JOLT
CONFIDENCE, RANDOM, RANDOM_NULL = c.zurich(6), c.zurich(6, True), c.zurich(0, True)
CONTROLS = ['none', RANDOM_NULL, CONFIDENCE, RANDOM]
TASKS = {'2-1_longform_qa.jsonl': 'Long-form QA', '2-2_finance_qa.jsonl': 'Finance QA',
         '5-1_alpacafarm.jsonl': 'AlpacaFarm'}


def cohorts(split_source):
    source = json.loads(split_source.read_text())
    everything = {r['pid']: r for r in load_prompts(10**9)}
    used = {everything[p]['prompt'] for pids in source.values() for p in pids}
    unused = {r['prompt']: r for r in everything.values() if r['prompt'] not in used}
    dev = [everything[p] for p in source['dev']]
    test = [everything[p] for p in source['calibration']] + list(unused.values())
    texts = [{r['prompt'] for r in part} for part in (dev, test)]
    if texts[0] & texts[1] or len(texts[0]) != len(dev) or len(texts[1]) != len(test):
        raise ValueError('Duplicate or overlapping prompts')

    def seeded(rows, seeds):
        # The generation seed is a hash of pid, so the suffix sets the seed. Seed 0
        # keeps the original pid, which is what makes earlier runs reusable.
        return [dict(r, pid=r['pid'] + (f'#{k}' if k else ''), prompt_id=r['pid']) for r in rows for k in seeds]

    return dict(dev=seeded(dev, (0,)), calibration=seeded(dev, CAL_SEEDS), test=seeded(test, TEST_SEEDS))


def reusable(args, steps):
    """The earlier development sweep, if it used the same model and decoder settings."""
    if steps != 300 or not args.reuse.exists():
        return False
    old = json.loads((args.reuse.parents[2] / 'settings.json').read_text())
    want = dict(model=c.MODEL, revision=REVISION, ppl_model=args.ppl_model, seed=0, gen_length=300, steps=300,
                block_length=25, gamma=.25, belief_topk=50, tilt='temperature_normalized')
    different = {k: old.get(k) for k, v in want.items() if old.get(k) != v}
    if different:
        raise ValueError(f'{args.reuse} used other settings: {different}')
    return True


def reuse_generations(args, path, rows, engine):
    """Copy this shard's matching earlier responses after rescoring them with the current detector."""
    mine = {r['pid']: r for r in rows[args.shard::args.num_shards]}
    path.mkdir(parents=True, exist_ok=True)
    output = path / f'gen_shard_{args.shard}_of_{args.num_shards}.jsonl'
    done = {(r['pid'], r['method']) for r in c.read_jsonl(output)} if output.exists() else set()
    copied = 0
    with output.open('a') as handle:
        for old in read_rows(args.reuse):
            key = old['pid'], old['method']
            if old['pid'] not in mine or old['method'] not in DEV or key in done:
                continue
            score = engine.detectors.score(old['response_ids'], old['prompt_len'])
            if old['prompt'] != mine[old['pid']]['prompt'] or abs(score['green_score'] - old['green_score']) > 1e-6:
                raise ValueError(f'Earlier response does not match the current code: {key}')
            handle.write(json.dumps({**old, **mine[old['pid']], 'reused': True}) + '\n')
            done.add(key)
            copied += 1
    print(f'Reused {copied} responses from {args.reuse}', flush=True)


def reuse_ppl(args, path):
    name = f"ppl_{args.ppl_model.replace('/', '_')}.jsonl"
    source, output = args.reuse / name, path / name
    if not source.exists():
        return
    copied = {(r['pid'], r['method']) for r in read_rows(path) if r.get('reused')}
    done = {(r['pid'], r['method']) for r in c.read_jsonl(output)} if output.exists() else set()
    with output.open('a') as handle:
        for row in c.read_jsonl(source):
            key = row['pid'], row['method']
            if key in copied and key not in done:
                handle.write(json.dumps(row) + '\n')
                done.add(key)


def load(args, path, rows, methods, quality=True):
    frame = c.load_frame(path, rows, methods, args.ppl_model if quality else None)
    ids = {r['pid']: r['prompt_id'] for r in rows}
    return frame.assign(prompt_id=frame.pid.map(ids), repeat4=frame.response_ids.map(c.repeat4))


def table(frame, column):
    """Responses by method, sorted by pid, so that columns can be subtracted pairwise."""
    return frame.pivot(index='pid', columns='method', values=column)


def estimate(values, frame):
    """Mean and 95% interval, resampling prompts so that seeds of one prompt stay together."""
    prompt = frame.drop_duplicates('pid').set_index('pid').prompt_id
    values = values.astype(float).groupby(prompt).mean()
    return (values.mean(), *c.ci(values))


def summarize(frame, threshold):
    detected = table(frame.assign(hit=frame.green_score > threshold), 'hit').astype(float)
    ppl = table(frame, 'log_ppl')
    records = []
    for name in detected:
        group = frame[frame.method == name]
        tpr, lo, hi = estimate(detected[name], frame)
        cost, cost_lo, cost_hi = estimate(ppl[name] - ppl['none'], frame)
        records.append(dict(method=name, n=len(group), n_prompts=group.prompt_id.nunique(), tpr=tpr, tpr_lo=lo, tpr_hi=hi,
                            dlog_ppl=cost, dlog_lo=cost_lo, dlog_hi=cost_hi,
                            n_quality_pairs=int((ppl[name] - ppl['none']).notna().sum()),
                            green_rate=group.green_rate.mean(), mean_tokens=group.n_tokens.mean(),
                            repeat4=group.repeat4.mean()))
    return pd.DataFrame(records)


def select(summary):
    """Highest development TPR within each cost target, for each method."""
    summary = summary.set_index('method')
    choices = []
    for target in TARGETS:
        for label, grid in (('JOLT-token', TOKEN), ('JOLT', JOLT)):
            group = summary.loc[grid]
            # Repetitive text has low perplexity, so perplexity alone would reward degeneration.
            group = group[group.repeat4 <= summary.repeat4['none'] + MAX_EXTRA_REPEAT]
            if target is not None:
                group = group[group.dlog_ppl <= target]
            if group.empty:
                choices.append(dict(target=target, label=label, method=None))
                continue
            best = group.sort_values(['tpr', 'dlog_ppl'], ascending=[False, True]).iloc[0]
            choices.append(dict(target=target, label=label, method=best.name, dev_tpr=float(best.tpr),
                                dev_dlog_ppl=float(best.dlog_ppl)))
    return choices


def contrast(frame, threshold, left, right):
    detected = table(frame.assign(hit=frame.green_score > threshold), 'hit').astype(float)
    ppl, repeat = table(frame, 'log_ppl'), table(frame, 'repeat4')
    out = dict(left=left, right=right)
    for key, values in (('tpr', detected[left] - detected[right]), ('ppl', ppl[left] - ppl[right]),
                        ('repeat4', repeat[left] - repeat[right])):
        out[f'{key}_difference'], out[f'{key}_lo'], out[f'{key}_hi'] = estimate(values, frame)
    return out


def remasking(frame, threshold):
    """Separate the cost of random order itself from the cost of watermarking under it."""
    ppl = table(frame, 'log_ppl')
    rows = {
        'DLM-KGW vs. confidence reference': ppl[RANDOM] - ppl['none'],
        'JOLT-token vs. confidence reference': ppl[CONFIDENCE] - ppl['none'],
        'Random order alone (unwatermarked)': ppl[RANDOM_NULL] - ppl['none'],
        'DLM-KGW vs. random reference': ppl[RANDOM] - ppl[RANDOM_NULL],
        'Watermark cost gap after matching references':
            (ppl[RANDOM] - ppl[RANDOM_NULL]) - (ppl[CONFIDENCE] - ppl['none']),
    }
    out = [dict(zip(('quantity', 'dlog_ppl', 'lo', 'hi'), (label, *estimate(v, frame)))) for label, v in rows.items()]
    pair = contrast(frame, threshold, CONFIDENCE, RANDOM)
    out.append(dict(quantity='TPR, JOLT-token minus DLM-KGW', tpr=pair['tpr_difference'],
                    lo=pair['tpr_lo'], hi=pair['tpr_hi']))
    return pd.DataFrame(out)


def target_name(target):
    return 'none' if target is None or pd.isna(target) else f'{target:.2f}'


def setting(name):
    config = c.method(name)
    return f"$({config['delta']:g},{config['order']:g})$" if config['family'] == 'joint' else f"${config['delta']:g}$"


def write_table(contrasts, path):
    lines = [r'\begin{tabular}{@{}llllrr@{}}', r'\toprule',
             r'Steps & Target $\Delta$ & JOLT $(\delta,\lambda)$ & JOLT-token $\delta$ & TPR diff. (points) & $\Delta$ diff. \\',
             r'\midrule']
    for row in contrasts.itertuples():
        target = 'No limit' if row.target == 'none' else row.target
        lines.append(f'{row.steps} & {target} & {setting(row.left)} & {setting(row.right)} & '
                     f'${100 * row.tpr_difference:+.1f}$ $[{100 * row.tpr_lo:.1f},{100 * row.tpr_hi:.1f}]$ & '
                     f'${row.ppl_difference:+.3f}$ $[{row.ppl_lo:.3f},{row.ppl_hi:.3f}]$ ' + r'\\')
    path.write_text('\n'.join(lines + [r'\bottomrule', r'\end{tabular}', '']))


def plot(dev, contrasts, path):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.size': 8, 'axes.spines.top': False, 'axes.spines.right': False,
                         'pdf.fonttype': 42, 'legend.fontsize': 7})
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.6), layout='constrained')
    for ax, steps, letter in zip(axes, STEPS, 'ab'):
        table_ = dev[dev.steps == steps]
        for label, grid, color, marker in (('JOLT-token', TOKEN, '#2675ad', 'o'), ('JOLT', JOLT, '#d87924', 'D')):
            group = table_[table_.method.isin(grid)].sort_values(['dlog_ppl', 'tpr'], ascending=[True, False])
            ax.scatter(group.dlog_ppl, 100 * group.tpr, color=color, marker=marker, s=12, alpha=.3)
            best = group[group.tpr > group.tpr.cummax().shift(fill_value=-1)]
            ax.plot(best.dlog_ppl, 100 * best.tpr, color=color, marker=marker, ms=3.5, lw=1, label=label)
        ax.axvline(0, color='.65', lw=.7)
        ax.set(title=f'({letter}) Development, {steps} steps', xlabel=r'$\Delta \log(\mathrm{PPL})$',
               ylabel='TPR at 1% calibration FPR (%)', ylim=(0, 105))
    axes[0].legend(frameon=False, loc='lower right')
    ax = axes[2]
    for i, (steps, color) in enumerate(zip(STEPS, ('#8458a5', '#3b8f5a'))):
        group = contrasts[contrasts.steps == steps]
        y = [[target_name(t) for t in TARGETS].index(t) + .2 * i - .1 for t in group.target]
        x = 100 * group.tpr_difference
        ax.errorbar(x, y, xerr=np.clip([x - 100 * group.tpr_lo, 100 * group.tpr_hi - x], 0, None), color=color, fmt='o', ms=3.5, lw=1,
                    label=f'{steps} steps')
    ax.axvline(0, color='.65', lw=.7)
    ax.set(title='(c) Test, JOLT minus JOLT-token', xlabel='TPR difference (points)', ylabel=r'Target $\Delta \log(\mathrm{PPL})$',
           yticks=range(len(TARGETS)), yticklabels=['No limit' if t is None else target_name(t) for t in TARGETS])
    ax.invert_yaxis()
    ax.legend(frameon=False)
    fig.savefig(path, bbox_inches='tight', pad_inches=.05)
    plt.close(fig)


def report(args, parts):
    tests, contrasts, controls, tasks, devs = [], [], [], [], []
    for steps in STEPS:
        root = args.root / f'steps{steps}'
        lock = json.loads((root / 'lock.json').read_text())
        threshold = lock['threshold']
        frame = load(args, root / 'test', parts['test'], lock['methods'])
        devs.append(pd.read_csv(root / 'dev_summary.csv').assign(steps=steps))
        tests.append(summarize(frame, threshold).assign(steps=steps))
        controls.append(remasking(frame, threshold).assign(steps=steps))
        for target in TARGETS:
            token, jolt = (next(s['method'] for s in lock['selections'] if s['target'] == target and s['label'] == label)
                           for label in ('JOLT-token', 'JOLT'))
            if token is None or jolt is None:
                print(f'{steps} steps, target {target_name(target)}: no setting met the target', flush=True)
                continue
            contrasts.append(dict(steps=steps, target=target_name(target), **contrast(frame, threshold, jolt, token)))
            for source, group in frame.groupby('source'):
                tasks.append(dict(steps=steps, target=target_name(target), task=TASKS[source],
                                  fpr=(group[group.method == 'none'].green_score > threshold).mean(),
                                  **contrast(group, threshold, jolt, token)))
    contrasts = pd.DataFrame(contrasts)
    # A detection gain counts as an answer only if the interval excludes zero.
    contrasts['jolt_helps'] = np.where(contrasts.tpr_lo > 0, 'yes', np.where(contrasts.tpr_hi < 0, 'no', 'unresolved'))
    controls = pd.concat(controls)
    pd.concat(tests).to_csv(args.root / 'test_summary.csv', index=False)
    contrasts.to_csv(args.root / 'contrasts.csv', index=False)
    pd.DataFrame(tasks).to_csv(args.root / 'contrasts_by_task.csv', index=False)
    controls.to_csv(args.root / 'remasking.csv', index=False)
    write_table(contrasts, args.root / 'contrasts.tex')
    plot(pd.concat(devs), contrasts, args.root / 'order_benefit.pdf')
    print(contrasts.round(3).to_string(index=False), controls.round(3).to_string(index=False), sep='\n\n')
    fpr = pd.concat(tests).query("method == 'none'")[['steps', 'tpr', 'tpr_lo', 'tpr_hi']]
    print('\nObserved test FPR (target 0.01)', fpr.round(4).to_string(index=False), sep='\n')


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('stage', choices=['sweep', 'lock', 'test', 'report'])
    parser.add_argument('--root', type=Path, default=Path('runs/order_benefit'))
    parser.add_argument('--split-source', type=Path, default=Path('runs/followup/splits.json'))
    parser.add_argument('--reuse', type=Path, default=Path('runs/followup/quality/dev/T0.5'),
                        help='Earlier 300-step development responses; regenerated if the folder is missing')
    parser.add_argument('--shard', type=int, default=int(os.environ.get('SLURM_ARRAY_TASK_ID', 0)))
    parser.add_argument('--num-shards', type=int, default=8)
    parser.add_argument('--batch-size', type=int, default=4, help='Perplexity scoring batch size')
    args = parser.parse_args()
    if not 0 <= args.shard < args.num_shards:
        parser.error('Invalid shard')
    vars(args).update(model=c.MODEL, revision=REVISION, ppl_model=c.PPL_MODEL, seed=0, steps=STEPS[0],
                      gen_length=300, block_length=25, commit_policy='topk')
    parts = cohorts(args.split_source)
    c.save_config(args.root / 'settings.json', dict(
        model=args.model, revision=REVISION, ppl_model=args.ppl_model, seed=args.seed, temperature=TEMP,
        steps=list(STEPS), gen_length=args.gen_length, block_length=args.block_length, num_shards=args.num_shards,
        targets=list(TARGETS), max_extra_repeat=MAX_EXTRA_REPEAT, grid=DEV, controls=CONTROLS,
        splits={k: [r['pid'] for r in v] for k, v in parts.items()}))

    if args.stage in ('sweep', 'test'):
        engine = ParallelGenerator(args)
        for steps in STEPS:
            args.steps = steps  # read by the generator on every call
            root = args.root / f'steps{steps}'
            if args.stage == 'sweep':
                runs = [('calibration', ['none']), ('dev', DEV)]
            else:
                runs = [('test', json.loads((root / 'lock.json').read_text())['methods'])]
            for cohort, methods in runs:
                path = root / cohort
                c.repair(path / f'gen_shard_{args.shard}_of_{args.num_shards}.jsonl')
                if cohort == 'dev' and reusable(args, steps):
                    reuse_generations(args, path, parts['dev'], engine)
                c.generate_run(args, path, parts[cohort], methods, TEMP, engine)
        return

    cohort = 'dev' if args.stage == 'lock' else 'test'
    paths = [args.root / f'steps{steps}' / cohort for steps in STEPS]
    for steps, path in zip(STEPS, paths):
        # Fail on missing generations before loading the 32B scorer.
        c.load_frame(path, parts[cohort], DEV if cohort == 'dev' else json.loads((path.parent / 'lock.json').read_text())['methods'])
        c.repair(path / f"ppl_{args.ppl_model.replace('/', '_')}.jsonl")
        if cohort == 'dev' and reusable(args, steps):
            reuse_ppl(args, path)
    c.ppl(args, paths)
    if args.stage == 'report':
        return report(args, parts)
    for steps, path in zip(STEPS, paths):
        null = c.load_frame(path.parent / 'calibration', parts['calibration'], ['none'])
        threshold = c.threshold(null.green_score)
        summary = summarize(load(args, path, parts['dev'], DEV), threshold)
        summary.to_csv(path.parent / 'dev_summary.csv', index=False)
        selections = select(summary)
        c.save_config(path.parent / 'lock.json', dict(threshold=threshold, selections=selections,
            methods=list(dict.fromkeys(CONTROLS + [s['method'] for s in selections if s['method']]))))
        print(f'{steps} steps', pd.DataFrame(selections).round(3).to_string(index=False), sep='\n', flush=True)


if __name__ == '__main__':
    main()
