from paper_style import *

def table(name, caption, headers, rows, *, columns=None, group_header=None, placement="htbp", wide=False):
    environment = "table*" if wide else "table"
    content = ["\\begin{" + environment + "}[" + placement + "]", "\\centering", "\\caption{"+caption+"}", "\\label{tab:"+name+"}",
               "\\small", "\\begin{tabular}{"+(columns or ("l"+"r"*(len(headers)-1)))+"}", "\\toprule"]
    if group_header:
        content.extend(group_header)
    content.extend([" & ".join(headers)+r" \\", "\\midrule"])
    for row in rows:
        if isinstance(row, str):
            content.append(row)
        else:
            content.append(" & ".join(map(str,row))+r" \\")
    content += ["\\bottomrule","\\end{tabular}","\\end{" + environment + "}"]
    (TABLES/(name+".tex")).write_text("\n".join(content)+"\n")

def main_results_table(summaries):
    comparisons = [
        ("JOLT-token", ("joint:delta=3,order=0.5", "zurich:delta=3.5"),
         ("joint:delta=4,order=0.5", "zurich:delta=5")),
        ("dgMARK ($B=1$)", ("joint:delta=3,order=1", "dgmark:beam=1"),
         ("joint:delta=3,order=2", "dgmark:beam=1")),
        ("dgMARK ($B=5$)", ("joint:delta=4,order=0.5", "dgmark:beam=5"),
         ("joint:delta=4,order=2", "dgmark:beam=5")),
    ]
    rows = []
    for comparator_label, greedy_keys, sampled_keys in comparisons:
        if rows:
            rows.append(r"\addlinespace[2pt]")
        pair_rows = [["JOLT"], [comparator_label]]
        for temp, keys in [("T0", greedy_keys), ("T0.5", sampled_keys)]:
            results = [summaries[temp].loc[key] for key in keys]
            best_tpr = max(round(100*result.tpr, 1) for result in results)
            best_cost = min(round(result.dlog_ppl, 3) for result in results)
            for row, result in zip(pair_rows, results):
                tpr = f"{100*result.tpr:.1f}"
                cost = f"{result.dlog_ppl:.3f}"
                if float(tpr) == best_tpr:
                    tpr = r"\textbf{" + tpr + "}"
                if float(cost) == best_cost:
                    cost = r"\textbf{" + cost + "}"
                delta = f"{result.delta:g}" if result.family != "dgmark" else ""
                order = f"{result.order:g}" if result.family != "dgmark" else ""
                row.extend([delta, order, tpr, cost])
        rows.extend(pair_rows)
    metric_headers = [r"$\delta$", r"$\lambda$", "TPR (\\%)", r"$\Delta\log\mathrm{PPL}$"]
    table(
        "operating_points",
        r"Detection at similar text quality on 200 shared prompts per temperature. "
        r"TPR uses thresholds calibrated to 1\% FPR. Better values within each pair are bolded; $B$ is beam width.",
        ["Method"] + metric_headers + metric_headers,
        rows, columns="@{}lccrrccrr@{}", placement="t", wide=True,
        group_header=[r"& \multicolumn{4}{c}{Greedy ($T=0$)} & \multicolumn{4}{c}{$T=0.5$} \\",
                      r"\cmidrule(lr){2-5} \cmidrule(lr){6-9}"],
    )

def inference_table(summaries):
    # Match each beam width to the closest observed JOLT TPR at T=0.5,
    # breaking ties by lower log perplexity.
    df = summaries["T0.5"]
    candidates = df[df.family == "joint"]
    rows = []
    for beam in (1, 3, 5):
        dgmark = df.loc[f"dgmark:beam={beam}"]
        tpr_gap = (candidates.tpr - dgmark.tpr).abs().round(6)
        jolt = candidates[tpr_gap == tpr_gap.min()].sort_values("log_ppl").iloc[0]
        best_tpr = max(dgmark.tpr, jolt.tpr)
        best_time = min(dgmark.gen_time_s, jolt.gen_time_s)
        row = [f"{beam}"]
        for result in [dgmark, jolt]:
            if result.family == "joint":
                row.extend([f"{result.delta:g}", f"{result.order:g}"])
            tpr = f"{100*result.tpr:.1f}"
            time = f"{result.gen_time_s:.2f}"
            if result.tpr == best_tpr:
                tpr = r"\textbf{" + tpr + "}"
            if result.gen_time_s == best_time:
                time = r"\textbf{" + time + "}"
            row.extend([tpr, f"{result.log_ppl:.3f}", time])
        rows.append(row)
    metric_headers = ["TPR (\\%)", r"$\log\mathrm{PPL}$", "Time (s)"]
    table(
        "inference_comparison",
        r"Mean inference time at $T=0.5$ ($n=200$), matched by TPR. "
        r"Higher TPR and faster times are bolded.",
        ["$B$"] + metric_headers + [r"$\delta$", r"$\lambda$"] + metric_headers,
        rows, columns="@{}crrrccrrr@{}", placement="t", wide=True,
        group_header=[r"\multicolumn{4}{c}{dgMARK} & \multicolumn{5}{c}{JOLT} \\",
                      r"\cmidrule(lr){1-4} \cmidrule(lr){5-9}"],
    )

def supplementary_tables(summaries):
    calibration_rows = []
    for detector, label in [("green_score", "Green-list"), ("dg_score", "dgMARK")]:
        row = [label]
        for temp in ["T0", "T0.5"]:
            df = summaries[temp]
            result = df[df.detector == detector].iloc[0]
            row.extend([f"{result.threshold:.4f}", f"{100*result.fpr:.1f}"])
        calibration_rows.append(row)
    table(
        "calibration", r"Thresholds calibrated on 400 unwatermarked prompts at each temperature, "
        r"with observed FPR on 200 development prompts. Green-list thresholds are $-\log_{10}p$; dgMARK thresholds are parity-match rates.",
        ["Detector", "Threshold", "FPR (\\%)", "Threshold", "FPR (\\%)"],
        calibration_rows, columns="@{}lrrrr@{}", placement="H",
        group_header=[r"& \multicolumn{2}{c}{Greedy} & \multicolumn{2}{c}{$T=0.5$} \\",
                      r"\cmidrule(lr){2-3} \cmidrule(lr){4-5}"],
    )
    temperature = pd.read_csv(RUN / "temperature/summary.csv")
    rows = []
    for method, label in [("zurich:delta=2", "JOLT-token"), ("joint:delta=2,order=1", "JOLT")]:
        configurations = temperature[temperature.method == method].sort_values("temperature")
        rows.append([label] + [f"{result.dlog_ppl:.3f}" for result in configurations.itertuples()])
    table(
        "temperature_cost", r"Change in log perplexity relative to unwatermarked text "
        r"at each temperature, using the settings in Figure~\ref{fig:temperature_sensitivity}.",
        ["Method", "Greedy", "$T=0.3$", "$T=0.5$", "$T=0.7$"],
        rows, columns="@{}lrrrr@{}", placement="H",
    )

def main():
    sweep=[]; runtime=[]
    summaries = {
        temp: pd.read_csv(QUALITY/temp/"summary.csv").set_index("method")
        for temp in ["T0", "T0.5"]
    }
    main_results_table(summaries)
    inference_table(summaries)
    supplementary_tables(summaries)
    for temp,df in summaries.items():
        label="Greedy" if temp=="T0" else "$0.5$"
        path=QUALITY/temp
        gen=records(path)
        for method,r in df.iterrows():
            sweep.append([label,("JOLT-token" if r.remasking=="random" else "JOLT-confidence") if r.family=="zurich" else {"joint":"JOLT","dgmark":"dgMARK","none":"Unwatermarked"}.get(r.family,r.family),"Conf." if r.remasking=="low_confidence" else "Random",f"{r.delta:g}",f"{r.order:g}",int(r.beam),f"{100*r.tpr:.1f}",f"{r.dlog_ppl:.3f}",f"{r.mean_tokens:.1f}"])
        for (method,gpu),g in gen.groupby(["method","gpu_name"]):
            if method not in ["joint:delta=4,order=2","dgmark:beam=1","dgmark:beam=3","dgmark:beam=5"]: continue
            runtime.append([label,method.replace("joint:delta=4,order=2","JOLT").replace("dgmark:beam=","dgMARK "),gpu.replace("NVIDIA ","").replace("-PCIE-"," "),len(g),f"{g.gen_time.mean():.2f}",f"{g.forward_passes.mean():.1f}",f"{g.observed_tokens.mean():.1f}"])
    # Split by temperature to keep each sweep on a single page.
    for label,suffix in [("Greedy","greedy"),("$0.5$","sampled")]:
        table("sweep_"+suffix,"Complete "+label+" development sweep.",["$T$","Method","Remask","$\\delta$","$\\lambda$","Beam","TPR (\\%)","Cost","Tokens"],[r for r in sweep if r[0]==label])
    table("runtime","Development inference costs by GPU.",["$T$","Method","GPU","$n$","Seconds","Passes","Tokens"],runtime)
    replay=pd.read_csv(SCHED/"replay_summary.csv")
    rows=[]
    for (delta,arm),g in replay[(replay.phase_scope=="phase") & (replay.arm!="confidence")].groupby(["delta","arm"]):
        rows.append([f"{delta:g}",arm.replace("order_","Guided ").replace("shuffled_","Shuffle "),f"{100*g.replaced.sum()/g.slots.sum():.2f}",f"{np.average(g.cutoff_confidence_gap,weights=g.n_cutoffs):.3f}",f"{g.confidence_regret.sum()/g.slots.sum():.4f}"])
    table("scheduler_replay","Identical-state replay diagnostics.",["$\\delta$","Arm ($\\lambda$)","Replacement (\\%)","Confidence gap","Confidence regret"],rows)

if __name__=="__main__":
    main()
