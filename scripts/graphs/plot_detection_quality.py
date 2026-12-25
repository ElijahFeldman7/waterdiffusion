from paper_style import *

HIGH_DELTA = ROOT / "runs/2026-12-19/high_tpr/llada-300-topk/dev"

def plot(full=False):
    fig, axes = plt.subplots(1,2,figsize=(6.4,2.8),sharey=True,layout="constrained")
    for ax, temp, title in zip(axes, ["T0","T0.5"], ["(a) Greedy","(b) $T=0.5$"]):
        df = pd.read_csv(QUALITY/temp/"summary.csv")
        token = df[(df.family=="zurich") & (df.remasking=="low_confidence")]
        if temp == "T0.5":
            # Add the higher-delta token-only runs (separate 100-prompt dev set) as ordinary points.
            hi = pd.read_csv(HIGH_DELTA/temp/"summary.csv")
            token = pd.concat([token, hi[(hi.family=="zurich") & (hi.remasking=="low_confidence") & (hi.delta >= 7)]])
        families = [(token, BLUE, "o", "Token-only (confidence)"),
                    (df[df.family=="joint"], ORANGE, "D", "JOLT")]
        families.append((df[(df.family=="zurich") & (df.remasking=="random")], GRAY, "s", "DLM-KGW (random)"))
        for group,color,marker,label in families:
            group = group.sort_values("dlog_ppl")
            if full:
                ax.scatter(group.dlog_ppl,100*group.tpr,color=color,marker=marker,alpha=.25,s=15)
            frontier = group[group.tpr > group.tpr.cummax().shift(fill_value=-1)]
            ax.plot(frontier.dlog_ppl,100*frontier.tpr,color=color,marker=marker,label=label,
                    ls="--" if color==GRAY else "-",lw=1)
        dg = df[df.family=="dgmark"]
        ax.scatter(dg.dlog_ppl,100*dg.tpr,marker="^",color=PURPLE,label="dgMARK",s=25)
        for row in dg.itertuples():
            offset = {1:(5,-11),3:(6,-11),5:(6,7)}[row.beam]
            ax.annotate("Base" if row.beam==1 else f"{row.beam}-beam",(row.dlog_ppl,100*row.tpr),
                        xytext=offset,textcoords="offset points",fontsize=6,ha="left",
                        arrowprops=dict(arrowstyle="-",color=PURPLE,lw=.5))
        if not full:
            # Mark the development comparison with the published remasking setup.
            joint, random = {
                "T0": ("joint:delta=3,order=0.5", "zurich:delta=5,random=1"),
                "T0.5": ("joint:delta=3,order=2", "zurich:delta=6,random=1"),
            }[temp]
            for method, marker, color in [(joint, "D", ORANGE), (random, "s", GRAY)]:
                row = df[df.method==method].iloc[0]
                ax.scatter(row.dlog_ppl,100*row.tpr,marker=marker,facecolor="none",
                           edgecolor=color,s=58,zorder=5)
        ax.axvline(0,color=".65",lw=.7)
        ax.set_xlim(-.025,.94)
        ax.set_ylim(0,105)
        ax.set_yticks(range(0,101,20))
        ax.set_title(title)
        ax.set_xlabel(r"$\Delta \log(\mathrm{PPL})$")
    axes[0].set_ylabel("TPR at 1% calibration FPR (%)")
    pairs = {}
    for ax in axes:
        pairs.update(dict(zip(*reversed(ax.get_legend_handles_labels()))))
    labels, handles = list(pairs), list(pairs.values())
    fig.legend(handles,labels,loc="outside lower center",ncol=len(labels),frameon=False)
    save(fig,"strength_sweeps" if full else "detection_quality")

if __name__=="__main__":
    plot()
