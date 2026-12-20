from paper_style import *
from scipy.stats import binom

def green(ids, vocab):
    pairs = np.unique(np.column_stack([ids[:-1],ids[1:]]), axis=0)
    z = pairs[:,0] + pairs[:,1]*vocab + 42
    with np.errstate(over="ignore"):
        z = z + np.int64(-7046029254386353131)
        z = (z ^ (z >> 30))*np.int64(-4658895280553007687)
        z = (z ^ (z >> 27))*np.int64(-7723592293110705685)
        z = z ^ (z >> 31)
    count = np.sum((z & ((1<<53)-1))/float(1<<53) < .25)
    return -np.log10(max(binom.sf(count-1,len(pairs),.25),np.finfo(float).tiny))

def score(row, length, vocab):
    ids = np.asarray(row.response_ids[:length],dtype=np.int64)
    if row.method.startswith("dgmark"):
        return np.mean(ids%2 == (row.prompt_len+np.arange(len(ids))+1)%2)
    return green(ids,vocab)

def prefixes(directory, methods, fixed=False):
    df = records(directory)
    null = records(RUN/"calibration/calibration/T0.5")
    # Verify the reconstructed detector against saved full-response scores.
    sample = df[(df.observed_tokens>10) & (df.family=="joint")].head(20)
    vocab = 126349  # Length of the LLaDA tokenizer vocabulary used by the saved run.
    assert all(abs(score(r,r.observed_tokens,vocab)-r.green_score)<1e-9
               for r in sample.itertuples()), "Saved green scores disagree with reconstructed detector"
    groups = [df[df.method==method].set_index("pid") for method in methods]
    result=[]
    for length in [50,100,200]:
        eligible = 200 if fixed else length
        ids = set.intersection(*(set(g[g.observed_tokens>=eligible].index) for g in groups))
        values=[]
        for method,g in zip(methods,groups):
            negative = null[null.observed_tokens>=length].copy()
            negative["method"]=method
            scores = sorted((score(r,length,vocab) for r in negative.itertuples()),reverse=True)
            cutoff = scores[int(.01*len(scores))]
            values.append(100*np.mean([score(r,length,vocab)>cutoff for r in g.loc[sorted(ids)].itertuples()]))
        result.append((length,len(ids),values))
    return result
