from paper_style import *

def table(name, caption, headers, rows, *, columns=None, group_header=None):
    content = ["\\begin{table}[htbp]", "\\centering", "\\caption{"+caption+"}", "\\label{tab:"+name+"}",
               "\\small", "\\begin{tabular}{"+(columns or ("l"+"r"*(len(headers)-1)))+"}", "\\toprule"]
    if group_header:
        content.extend(group_header)
    content.extend([" & ".join(headers)+r" \\", "\\midrule"])
    for row in rows:
        if isinstance(row, str):
            content.append(row)
        else:
            content.append(" & ".join(map(str,row))+r" \\")
    content += ["\\bottomrule","\\end{tabular}","\\end{table}"]
    (TABLES/(name+".tex")).write_text("\n".join(content)+"\n")

def metric(value, better):
    return r"\textbf{"+value+"}" if better else value

def signed(x, digits=1):
    return f"{x:+.{digits}f}"

def main():
    sweep=[]; runtime=[]; calibration=[]
    summaries = {
        temp: pd.read_csv(QUALITY/temp/"summary.csv").set_index("method")
        for temp in ["T0", "T0.5"]
    }
    methods = [
        ("Unwatermarked", "none", None),
        ("JOLT-confidence", "zurich:delta=1", 0),
        ("JOLT-token (Zurich)", "zurich:delta=1,random=1", 0),
        ("JOLT", "joint:delta=1,order=0.5", 0.5),
        ("JOLT", "joint:delta=1,order=1", 1),
        ("JOLT", "joint:delta=1,order=2", 2),
    ]
    comparisons=[]
    for label, method, strength in methods:
        if label == "JOLT" and strength == 0.5:
            comparisons.append(r"\midrule")
        row = [label if label != "JOLT" or strength == 1 else "", "$-$" if strength is None else f"{strength:g}"]
        for df in summaries.values():
            values = df.loc[method]
            watermarked = df.loc[[key for _,key,lam in methods if lam is not None]]
            best_tpr = values.tpr == watermarked.tpr.max()
            best_ppl = round(values.log_ppl,3) == round(watermarked.log_ppl.min(),3)
            row.extend([metric(f"{100*values.tpr:.1f}", strength is not None and best_tpr),
                        metric(f"{values.log_ppl:.3f}", strength is not None and best_ppl)])
        comparisons.append(row)
    for temp,df in summaries.items():
        label="Greedy" if temp=="T0" else "$0.5$"
        path=QUALITY/temp
        gen=records(path)
        for method,r in df.iterrows():
            sweep.append([label,("JOLT-token" if r.remasking=="random" else "JOLT-confidence") if r.family=="zurich" else {"joint":"JOLT","dgmark":"dgMARK","none":"Unwatermarked"}.get(r.family,r.family),"Conf." if r.remasking=="low_confidence" else "Random",f"{r.delta:g}",f"{r.order:g}",int(r.beam),f"{100*r.tpr:.1f}",f"{r.dlog_ppl:.3f}",f"{r.mean_tokens:.1f}"])
        for (method,gpu),g in gen.groupby(["method","gpu_name"]):
            if method not in ["joint:delta=4,order=2","dgmark:beam=1","dgmark:beam=3","dgmark:beam=5"]: continue
            runtime.append([label,method.replace("joint:delta=4,order=2","JOLT").replace("dgmark:beam=","dgMARK "),gpu.replace("NVIDIA ","").replace("-PCIE-"," "),len(g),f"{g.gen_time.mean():.2f}",f"{g.forward_passes.mean():.1f}",f"{g.observed_tokens.mean():.1f}"])
        for detector,g in df.groupby("detector"):
            r=g.iloc[0]
            calibration.append([label,detector.replace("_score",""),int(r.n_calibration),f"{r.threshold:.4f}",f"{100*r.fpr:.1f}"])
    table("operating_points", "Detection and text quality at $\\delta=1$ ($n=200$). JOLT-token uses the Zurich random-remasking method. JOLT-confidence uses confidence remasking with $\\lambda=0$.",
          ["Method", "$\\lambda$", "TPR (\\%)", "$\\log$ PPL", "TPR (\\%)", "$\\log$ PPL"],
          comparisons, columns="lccccc",
          group_header=[r"& & \multicolumn{2}{c}{Greedy} & \multicolumn{2}{c}{$T=0.5$}" + r" \\",
                        r"\cmidrule(lr){3-4} \cmidrule(lr){5-6}"])
    # Split by temperature to keep each sweep on a single page.
    for label,suffix in [("Greedy","greedy"),("$0.5$","sampled")]:
        table("sweep_"+suffix,"Complete "+label+" development sweep.",["$T$","Method","Remask","$\\delta$","$\\lambda$","Beam","TPR (\\%)","Cost","Tokens"],[r for r in sweep if r[0]==label])
    table("runtime","Development inference costs by GPU.",["$T$","Method","GPU","$n$","Seconds","Passes","Tokens"],runtime)
    table("calibration","Detector calibration and observed development FPR.",["$T$","Detector","Negatives","Threshold","FPR (\\%)"],calibration)
    p=pd.read_csv(RUN/"temperature/paired.csv")
    p=p[p.right=="zurich:delta=2"]
    table("temperature_cost","Additional log-perplexity from joint scheduling.",["$T$","Cost difference","95\\% CI"],[[f"{r.temperature:g}",signed(r.quality_difference,3),f"[{signed(r.quality_lo,3)}, {signed(r.quality_hi,3)}]"] for r in p.itertuples()])
    replay=pd.read_csv(SCHED/"replay_summary.csv")
    rows=[]
    for (delta,arm),g in replay[(replay.phase_scope=="phase") & (replay.arm!="confidence")].groupby(["delta","arm"]):
        rows.append([f"{delta:g}",arm.replace("order_","Guided ").replace("shuffled_","Shuffle "),f"{100*g.replaced.sum()/g.slots.sum():.2f}",f"{np.average(g.cutoff_confidence_gap,weights=g.n_cutoffs):.3f}",f"{g.confidence_regret.sum()/g.slots.sum():.4f}"])
    table("scheduler_replay","Identical-state replay diagnostics.",["$\\delta$","Arm ($\\lambda$)","Replacement (\\%)","Confidence gap","Confidence regret"],rows)

if __name__=="__main__":
    main()
