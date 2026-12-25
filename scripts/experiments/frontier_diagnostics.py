"""Secondary endpoints on locked, paired operating points."""
import json
import os
import socket

import numpy as np
import pandas as pd
import torch
from scipy.stats import spearmanr

from scripts.benchmark import stable_seed
from scripts.experiments import common as c
from scripts.experiments.heldout import ParallelGenerator, DREAM


def measure(args, rows, lock, test):
    engine = ParallelGenerator(args)
    pair = lock['comparisons']['detection']
    methods = [pair['joint'],pair['token']]
    if args.model != DREAM and args.steps == 300:
        methods += [c.dgmark(5)]
    rows = sorted(rows, key=lambda r: stable_seed('timing', r['pid']))[:48]
    for m in methods:
        engine.run(rows[0],m,args.temp)
    file = test/f'timing_{args.shard}.jsonl'
    done = {r['pid'] for r in c.read_jsonl(file)} if file.exists() else set()
    with file.open('a') as handle:
        for row in rows[args.shard::args.num_shards]:
            if row['pid'] in done:
                continue
            runs = []
            rng = np.random.default_rng(stable_seed('order', row['pid']))
            for repeat in range(2):
                for m in rng.permutation(methods):
                    record = engine.run(row,str(m),args.temp)
                    runs.append(dict(method=str(m),repeat=repeat,seconds=record['gen_time'],
                                     tokens=record['n_tokens'],calls=record['forward_passes']))
            print(json.dumps(dict(pid=row['pid'],gpu=engine.gpu_name,node=socket.gethostname(),
                                  job=os.getenv('SLURM_JOB_ID'),runs=runs)),file=handle,flush=True)


def variance(args, rows, lock, test):
    # Use an unwatermarked reference path so the predictor sees neither outcome.
    from scripts.experiments.decoding import generate
    engine = ParallelGenerator(args)
    wm = engine.watermark(c.method('none'))
    file = test/f'variance_{args.shard}.jsonl'
    done = {r['pid'] for r in c.read_jsonl(file)} if file.exists() else set()
    with file.open('a') as handle:
        for row in rows[args.shard::args.num_shards]:
            if row['pid'] in done:
                continue
            states = []
            def observe(wm,x,cand,proposals,base,gain,logits,start,end,temp,k,step):
                def beliefs(pos):
                    return wm._belief(pos.clamp(start,end-1),x,x==engine.mask,logits,temp)
                ids,p = beliefs(cand)
                left,l = beliefs(cand-1)
                right,r = beliefs(cand+1)
                reward = (wm._G(left[:,:,None],ids[:,None,:])*l[:,:,None]).sum(1)*(cand>start)[:,None]
                reward += (wm._G(ids[:,:,None],right[:,None,:])*r[:,None,:]).sum(2)*(cand+1<end)[:,None]
                vtok = (p*(reward-(p*reward).sum(1,keepdim=True)).square()).sum()
                pi = (base/.5).softmax(0)
                vord = (pi*(gain-(pi*gain).sum()).square()).sum()
                states.append(torch.stack([vtok,vord]))
            chat = engine.tokenizer.apply_chat_template([{'role':'user','content':row['prompt']}],
                                                        add_generation_prompt=True,tokenize=False)
            prompt = engine.tokenizer(chat,return_tensors='pt').input_ids.to(engine.device)
            torch.manual_seed(stable_seed(args.seed,'variance',row['pid']))
            generate(engine.model,prompt,wm=wm,steps=args.steps,gen_length=args.gen_length,
                     block_length=args.block_length,temperature=args.temp,remasking='low_confidence',
                     mask_id=engine.mask,replay=observe)
            phases = torch.stack(states).reshape(3,-1,2).sum(1).tolist()
            print(json.dumps(dict(pid=row['pid'],phases=phases)),file=handle,flush=True)


def diagnostics(args, rows, lock, test, frame):
    pair = lock['comparisons']['detection']
    records = []
    for f in test.glob('timing_*.jsonl'):
        for row in c.read_jsonl(f):
            records.extend(dict(pid=row['pid'],gpu=row['gpu'],**run) for run in row['runs'])
    timing = pd.DataFrame(records)
    if timing.pid.nunique() != 48 or not timing.groupby(['pid','method']).size().eq(2).all():
        raise ValueError('Incomplete timing panel')
    perf = timing.groupby(['gpu','pid','method'])[['seconds','tokens','calls']].mean().reset_index()
    perf['seconds_per_token'] = perf.seconds/perf.tokens.replace(0,np.nan)
    perf.groupby(['gpu','method']).agg(n=('pid','size'),seconds=('seconds','mean'),
        calls=('calls','mean'),seconds_per_token=('seconds_per_token','mean')).to_csv(test/'timing.csv')
    wide = perf.pivot(index='pid',columns='method',values='seconds')
    differences = []
    for m in wide.columns:
        if m != pair['joint']:
            delta = wide[pair['joint']]-wide[m]
            differences.append(dict(baseline=m,seconds_difference=delta.mean(),ci=c.ci(delta),
                                    speedup=wide[m].mean()/wide[pair['joint']].mean()))
    c.write_json(test/'latency.json',differences)
    if 'shuffled' not in lock:
        return
    states = {r['pid']:np.array(r['phases']) for f in test.glob('variance_*.jsonl') for r in c.read_jsonl(f)}
    if set(states) != {r['pid'] for r in rows}:
        raise ValueError('Incomplete variance panel')
    scores = frame.pivot(index='pid',columns='method',values='green_score')
    v = np.stack([states[p] for p in scores.index])
    data = pd.DataFrame(index=scores.index)
    for name,values in [('all',v.sum(1)),('early',v[:,0]),('middle',v[:,1]),('late',v[:,2])]:
        data[name] = np.sqrt(1+values[:,1]/np.where(values[:,0]>0,values[:,0],np.nan))-1
    a,b = scores[pair['joint']],scores[lock['fixed_token']]
    threshold = lock['thresholds']['green_score']
    data['score_gain'] = a-b
    data['detection_gain'] = (a>threshold).astype(int)-(b>threshold).astype(int)
    data.to_csv(test/'variance_by_prompt.csv')
    rng = np.random.default_rng(2027)
    results = []
    for field in ('score_gain','detection_gain'):
        x = data[['all',field]].dropna().to_numpy()
        def rho(z):
            return spearmanr(z[:,0],z[:,1])[0] if np.ptp(z[:,1]) and np.ptp(z[:,0]) else np.nan
        draws = [rho(x[rng.integers(len(x),size=len(x))]) for _ in range(2000)]
        lo,hi = np.nanquantile(draws,[.025,.975])
        results.append(dict(endpoint=field,n=len(x),rho=rho(x),lo=lo,hi=hi))
    pd.DataFrame(results).to_csv(test/'prediction.csv',index=False)


def run(args,parts,lock,dev,test,null):
    stage = args.stage
    if stage == 'bench':
        return measure(args,parts['test'],lock,test)
    if stage == 'variance':
        if 'shuffled' in lock:
            variance(args,parts['test'],lock,test)
        return
    if stage == 'ratings':
        key = pd.read_csv(test/'key.csv')
        sheet = pd.read_csv(args.ratings)
        rated = key.merge(sheet,on='id',validate='one_to_one')
        if len(rated)!=len(key) or not rated.preference.isin(['A','B','tie']).all():
            raise ValueError('Expected one A/B/tie per item')
        wins = (rated.preference==rated.joint).astype(float)+.5*(rated.preference=='tie')
        c.write_json(test/'preference.json',dict(n=len(wins),joint_share=wins.mean(),
                     ties=int((rated.preference=='tie').sum()),ci=c.ci(wins)))
        return
    frame = c.load_frame(test,parts['test'],lock['methods'])
    if stage == 'diagnostics':
        return diagnostics(args,parts['test'],lock,test,frame)
    from scripts.experiments.robustness import compare as rb
    pair = lock['comparisons']['detection']
    names = ['none',pair['token'],pair['joint']]
    source = pd.concat([frame[frame.method.isin(names)].assign(split='test'),
                        null.assign(split='calibration')],ignore_index=True)
    kind = 'paraphrase' if stage.startswith('paraphrase') else 'local'
    attacks = ['instruction'] if kind=='paraphrase' else ['deletion','insertion','substitution']
    path = test/kind
    path.mkdir(exist_ok=True)
    if not stage.endswith('report'):
        base = args.root.parent.parent/'high_tpr'/args.root.name/'dev'/dev.name
        vocab = rb.edit_vocabulary(c.load_frame(base,parts['dev'],['none']).completion)
        rb.transform(args,path,source,attacks,kind,vocab)
        return
    results = rb.load_results(path,source,attacks,kind)
    rb.summarize(results,kind).to_csv(path/'summary.csv',index=False)
    records = []
    for (attack,severity),group in results.groupby(['attack','severity'],dropna=False):
        scores = rb.score_series(group,'scores','full','green_score')
        cutoff = c.threshold(scores[group.split=='calibration'])
        wide = group[group.split=='test'].assign(score=scores).pivot(index='pid',columns='method',values='score')
        for rule,t in [('recalibrated',cutoff),('frozen',lock['thresholds']['green_score'])]:
            hits = (wide>t).astype(float)
            diff = hits[pair['joint']]-hits[pair['token']]
            lo,hi = c.ci(diff)
            records.append(dict(attack=attack,severity=severity,rule=rule,fpr=hits.none.mean(),
                                joint=hits[pair['joint']].mean(),token=hits[pair['token']].mean(),
                                difference=diff.mean(),lo=lo,hi=hi))
    pd.DataFrame(records).to_csv(path/'paired.csv',index=False)
    if kind=='paraphrase':
        args.blind_size=30
        rb.blind_fidelity(args,path,results,source)
