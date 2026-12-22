"""Development refinement, frozen comparisons and holdout inference for JOLT."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import binomtest

from scripts.benchmark import stable_seed, read_rows
from scripts.experiments import common as c
from scripts.experiments.heldout import ParallelGenerator, DREAM
from scripts.experiments.high_tpr import GRID, cohorts

TARGET = .975
BAND = .015
COST = .025
SHARDS = 32


def refinement(dev):
    # Refine both sides of the closest point on each fixed-order curve.
    extra = []
    for strength, curve in dev[dev.family != 'none'].groupby('order'):
        curve = curve.sort_values('delta').reset_index(drop=True)
        i = (curve.tpr - TARGET).abs().idxmin()
        d = curve.delta.iloc[i]
        values = [(d + curve.delta.iloc[j]) / 2 for j in (i-1, i+1) if 0 <= j < len(curve)]
        if strength == 0:
            values += [d + offset for offset in (-.5,-.25,.25,.5)]
            extra.extend(c.joint(v,.5) for v in (d-1,d,d+1))
        if curve.tpr.max() < TARGET:
            values += [curve.delta.max() + 2]
        if i == 0 and curve.tpr.iloc[0] > TARGET:
            values += [d - 1]
        extra.extend(c.joint(v, strength) if strength else c.zurich(v) for v in values)
    return sorted(set(extra) - set(GRID))


def lock_points(dev, null):
    token = list(dev[dev.family == 'zurich'].itertuples())
    joint = list(dev[dev.family == 'joint'].itertuples())
    pairs = [(a, b) for a in token for b in joint]
    def distance(r):
        return abs(r.tpr - TARGET)
    def near(a, b):
        return max(distance(a), distance(b)) <= BAND and abs(a.tpr-b.tpr) <= BAND
    def pair(a, b, ok):
        return dict(token=a.method, joint=b.method, matched=bool(ok),
                    dev_tpr=[a.tpr, b.tpr], dev_cost=[a.dlog_ppl, b.dlog_ppl])

    # Minimize cost independently within the target band, subject to closeness.
    eligible = [(a,b) for a,b in pairs if near(a,b)]
    a,b = min(eligible or pairs, key=lambda p: (
        0 if eligible else max(map(distance,p)), sum(r.log_ppl for r in p),
        abs(p[0].tpr-p[1].tpr), p[0].method, p[1].method))
    comparisons = {'detection': pair(a,b,eligible != [])}
    # Set a common budget from the token-only curve, without looking at joint gains.
    anchor = min(token, key=lambda r: (distance(r), r.log_ppl))
    budget = anchor.dlog_ppl
    comparisons['quality'] = None
    # Fix token optimum first so a weaker token control cannot create a match.
    best = lambda rows: min(rows, key=lambda r: (-r.tpr, r.log_ppl, r.method))
    a = best([r for r in token if abs(r.dlog_ppl-budget) <= COST])
    feasible = [r for r in joint if abs(r.dlog_ppl-budget) <= COST and abs(r.dlog_ppl-a.dlog_ppl) <= COST]
    if feasible:
        comparisons['quality'] = pair(a, best(feasible), True)
    methods = ['none', anchor.method, a.method]
    for item in comparisons.values():
        if item:
            methods.extend([item['token'], item['joint']])
    methods.append(c.zurich(b.delta))
    return dict(comparisons=comparisons, budget=budget, methods=list(dict.fromkeys(methods)),
                fixed_token=c.zurich(b.delta), thresholds=c.calibrated(null))


def seed_rows(args, path, rows, methods, sources):
    # Only import complete, compatible records. Always rescore test outputs together.
    path.mkdir(parents=True, exist_ok=True)
    prompts = {r['pid']: (i % SHARDS, r['prompt']) for i,r in enumerate(rows)}
    done = {(r['pid'], r['method']) for r in read_rows(path)}
    for src in sources:
        for r in read_rows(src):
            key = r['pid'], r['method']
            if key in done or key[0] not in prompts or key[1] not in methods:
                continue
            shard, prompt = prompts[key[0]]
            if prompt != r['prompt'] or args.temp != r['temperature']:
                raise ValueError(f'Incompatible generation in {src}')
            with (path / f'gen_shard_{shard}_of_{SHARDS}.jsonl').open('a') as f:
                f.write(json.dumps(r)+'\n')
            done.add(key)


def interval(binary):
    ci = binomtest(int(binary.sum()), len(binary)).proportion_ci(method='wilson')
    return ci.low, ci.high


def inference(frame, null, lock, path):
    summary = c.summarize(frame, null)
    cutoff = c.threshold(null.green_score)
    negatives = frame[frame.method == 'none'].green_score.to_numpy()
    fpr = negatives > cutoff
    summary['fpr_lo'], summary['fpr_hi'] = interval(fpr)
    # Jointly resample the calibration scores and paired evaluation prompts.
    rng = np.random.default_rng(2027)
    cal = null.green_score.to_numpy()
    draws = rng.choice(cal, size=(5000,len(cal)))
    k = int(c.FPR*len(cal))
    thresholds = -np.partition(-draws,k,axis=1)[:,k,None]
    idx = rng.integers(len(negatives),size=(len(draws),len(negatives)))
    summary['fpr_resampled_lo'],summary['fpr_resampled_hi'] = np.quantile(
        (negatives[idx] > thresholds).mean(1), [.025,.975])
    groups = {m:g.set_index('pid').sort_index() for m,g in frame.groupby('method')}
    for i,r in summary.iterrows():
        scores = groups[r.method].green_score.to_numpy()
        summary.loc[i,['tpr_wilson_lo','tpr_wilson_hi']] = interval(scores > cutoff)
        summary.loc[i,['tpr_resampled_lo','tpr_resampled_hi']] = np.quantile(
            (scores[idx] > thresholds).mean(1), [.025,.975])
    summary.to_csv(path/'summary.csv',index=False)
    pairs = dict(lock['comparisons'])
    guided = pairs['detection']['joint']
    pairs['fixed_delta'] = dict(joint=guided,token=lock['fixed_token'])
    if 'shuffled' in lock:
        pairs['shuffled'] = dict(joint=guided,token=lock['shuffled'])
    records = []
    for name, spec in pairs.items():
        if not spec:
            records.append(dict(comparison=name,status='no development match'))
            continue
        a,b = spec['joint'],spec['token']
        result = c.paired_comparison(frame,null,a,b)
        g,h = groups[a],groups[b]
        delta = (g.green_score.to_numpy()[idx] > thresholds).astype(float) - (h.green_score.to_numpy()[idx] > thresholds)
        lo,hi = np.quantile(delta.mean(1),[.025,.975])
        result.update(comparison=name,dev_matched=spec.get('matched'),resampled_lo=lo,resampled_hi=hi,
                      point_cost_close=abs(result['quality_difference']) <= COST,
                      point_tpr_close=abs(result['tpr_difference']) <= BAND,
                      both_near_target=all(abs((x.green_score>cutoff).mean()-TARGET)<=BAND for x in (g,h)),
                      cost_ci_inside_band=result['quality_lo']>=-COST and result['quality_hi']<=COST,
                      tpr_ci_inside_band=lo>=-BAND and hi<=BAND)
        for field in ('n_tokens','forward_passes','gen_time','green_rate'):
            diff = (g[field]-h[field]).dropna()
            result[field+'_diff'] = diff.mean()
            result[field+'_lo'],result[field+'_hi'] = c.ci(diff)
        records.append(result)
    pd.DataFrame(records).to_csv(path/'paired.csv', index=False)
    blind(groups[guided],groups[pairs['detection']['token']],path)


def blind(joint,token,path):
    rng = np.random.default_rng(stable_seed('blind',str(path)))
    sheet, key = [], []
    for i,pid in enumerate(rng.choice(joint.index,100,replace=False)):
        a,b = rng.permutation(['A','B'])
        sheet.append(dict(id=i,prompt=joint.loc[pid,'prompt'],**{a:joint.loc[pid,'completion'],
                          b:token.loc[pid,'completion']}, preference='',notes=''))
        key.append(dict(id=i,pid=pid,joint=a))
    for file,data in [('blind.csv',sheet),('key.csv',key)]:
        if not (path/file).exists():
            pd.DataFrame(data).to_csv(path/file,index=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    c.add_options(parser)
    parser.add_argument('stage',choices=['calibrate','grid','grid-score','plan','refine','lock','test','report','bench','variance','diagnostics','edit','paraphrase','edits-report','paraphrase-report','ratings'])
    parser.add_argument('--previous',type=Path,required=True)
    parser.add_argument('--split-source',type=Path,required=True)
    parser.add_argument('--calibration-source',type=Path,required=True)
    parser.add_argument('--temp',type=float,required=True)
    parser.add_argument('--ratings',type=Path)
    args = parser.parse_args()
    args.commit_policy = 'topk'
    if not 0 <= args.shard < args.num_shards <= SHARDS:
        parser.error('Invalid worker index or count')
    if not (args.previous/'splits.json').exists():
        from scripts.experiments.heldout import cohorts as original_cohorts
        original_cohorts(argparse.Namespace(**{**vars(args), 'root':args.previous}))
    parts = cohorts(args)
    tag = f'T{args.temp:g}'
    source = args.root.parent.parent/'high_tpr'/args.root.name
    if args.stage not in ('calibrate', 'grid', 'grid-score') and not (source/'dev'/tag/'summary.csv').is_file():
        source = args.previous.parent.parent/'high_tpr'/args.root.name
    dev,test = [args.root/k/tag for k in ('dev','test')]
    if args.stage in ('calibrate','grid','grid-score'):
        args.root = source
        c.save_config(source/'settings.json',dict(model=args.model,revision=args.revision,
            steps=args.steps,seed=args.seed,gen_length=args.gen_length,block_length=args.block_length,
            policy=args.commit_policy,ppl_model=args.ppl_model,grid=GRID,targets=[.90,.95,.99]))
        c.save_config(source/'splits.json',{k:[r['pid'] for r in v] for k,v in parts.items()})
        folder = source/'dev'/tag
        if args.stage == 'grid-score':
            calibration = c.load_frame(args.calibration_source/tag,parts['calibration'],['none'])
            c.load_frame(folder,parts['dev'],GRID)
            c.ppl(args,[folder])
            scored = c.load_frame(folder,parts['dev'],GRID,args.ppl_model)
            c.summarize(scored,calibration).to_csv(folder/'summary.csv',index=False)
        else:
            is_cal = args.stage=='calibrate'
            folder = args.calibration_source/tag if is_cal else folder
            rows = parts['calibration' if is_cal else 'dev']
            methods = ['none'] if is_cal else GRID
            existing = {(r['pid'],r['method']) for f in folder.glob('gen_shard_*.jsonl') if not f.name.endswith(f'_of_{args.num_shards}.jsonl') for r in c.read_jsonl(f)}
            if all((r['pid'],m) in existing for r in rows for m in methods):
                return
            if any(not f.name.endswith(f'_of_{args.num_shards}.jsonl') for f in folder.glob('gen_shard_*.jsonl')):
                raise ValueError(f'Partial grid in {folder}: resume with the original worker count or use a fresh root')
            c.generate_run(args,folder,rows,methods,args.temp,ParallelGenerator(args))
        return
    null = c.load_frame(args.calibration_source/tag,parts['calibration'],['none'])
    plan = dev/'plan.json'
    stage = args.stage
    if stage == 'plan':
        settings = json.loads((source/'settings.json').read_text())
        for key in ('model','revision','steps','seed','gen_length','block_length','ppl_model'):
            if settings[key] != getattr(args,key):
                raise ValueError(key)
        if settings['policy'] != 'topk' or settings['grid'] != GRID:
            raise ValueError('Incompatible first sweep')
        c.save_config(args.root/'settings.json',dict(source=settings,target=TARGET,band=BAND,cost=COST,shards=SHARDS))
        baseline = c.load_frame(source/'dev'/tag,parts['dev'],GRID,args.ppl_model)
        summary = c.summarize(baseline,null)
        c.save_config(plan,dict(extra=refinement(summary)))
        return
    extra = json.loads(plan.read_text())['extra']
    if stage in ('refine','test'):
        methods = extra if stage=='refine' else json.loads((dev/'lock.json').read_text())['methods']
        path,rows = (dev,parts['dev']) if stage=='refine' else (test,parts['test'])
        workers = args.num_shards
        args.num_shards = SHARDS
        engine = None
        for shard in range(args.shard,SHARDS,workers):
            args.shard = shard
            file = path/f'gen_shard_{shard}_of_{SHARDS}.jsonl'
            done = {(r['pid'],r['method']) for r in c.read_jsonl(file)} if file.exists() else set()
            if any((r['pid'],m) not in done for r in rows[shard::SHARDS] for m in methods):
                engine = engine or ParallelGenerator(args)
                c.generate_run(args,path,rows,methods,args.temp,engine)
        return
    if stage == 'lock':
        base = c.load_frame(source/'dev'/tag,parts['dev'],GRID,args.ppl_model)
        c.load_frame(dev,parts['dev'],extra)
        c.ppl(args,[dev])
        frame = pd.concat([base,c.load_frame(dev,parts['dev'],extra,args.ppl_model)])
        summary = c.summarize(frame,null)
        summary.to_csv(dev/'summary.csv',index=False)
        lock = lock_points(summary,null)
        if args.model != DREAM and args.steps==300:
            spec = c.method(lock['comparisons']['detection']['joint'])
            lock['shuffled'] = c.joint(spec['delta'],spec['order'],True)
            lock['methods'].append(lock['shuffled'])
        c.save_config(dev/'lock.json',lock)
        previous = [root/'test'/tag for root in (source,args.previous) if (root/'test'/tag/'summary.csv').exists()]
        seed_rows(args,test,parts['test'],lock['methods'],previous)
        return
    lock = json.loads((dev/'lock.json').read_text())
    if lock['thresholds'] != c.calibrated(null):
        raise ValueError('Calibration changed')
    if stage == 'report':
        c.load_frame(test,parts['test'],lock['methods'])
        c.ppl(args,[test])
        inference(c.load_frame(test,parts['test'],lock['methods'],args.ppl_model),null,lock,test)
    else:
        from scripts.experiments.frontier_diagnostics import run
        run(args,parts,lock,dev,test,null)


if __name__ == '__main__':
    main()
