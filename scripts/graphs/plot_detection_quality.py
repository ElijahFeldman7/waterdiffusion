from paper_style import *

def plot(full=False):
    fig, axes = plt.subplots(1,2,figsize=(6.4,2.8),sharey=True,layout="constrained")
    for ax, temp, title in zip(axes, ["T0","T0.5"], ["(a) Greedy","(b) $T=0.5$"]):
        df = pd.read_csv(QUALITY/temp/"summary.csv")
        families = [(df[(df.family=="zurich") & (df.remasking=="low_confidence")], BLUE, "o", "JOLT-confidence"),
                    (df[df.family=="joint"], ORANGE, "D", "JOLT")]
        if full:
            families.append((df[(df.family=="zurich") & (df.remasking=="random")], GRAY, "s", "JOLT-token (Zurich)"))
        for group,color,marker,label in families:
            group = group.sort_values("dlog_ppl")
            ax.scatter(group.dlog_ppl,100*group.tpr,color=color,marker=marker,alpha=.25,s=15)
            frontier = group[group.tpr > group.tpr.cummax().shift(fill_value=-1)]
            ax.plot(frontier.dlog_ppl,100*frontier.tpr,color=color,marker=marker,label=label,lw=1)
        dg = df[df.family=="dgmark"]
        ax.scatter(dg.dlog_ppl,100*dg.tpr,marker="^",color=PURPLE,label="dgMARK",s=25)
        for row in dg.itertuples():
            offset = {1:(-5,-12),3:(5,-12),5:(10,6)}[row.beam]
            align = "right" if row.beam==1 else "left"
            ax.annotate("Base" if row.beam==1 else f"{row.beam}-beam",(row.dlog_ppl,100*row.tpr),
                        xytext=offset,textcoords="offset points",fontsize=6,ha=align,
                        arrowprops=dict(arrowstyle="-",color=PURPLE,lw=.5))
        if temp=="T0.5":
            row = df[df.method=="joint:delta=4,order=2"].iloc[0]
            ax.scatter(row.dlog_ppl,100*row.tpr,marker="D",facecolor="none",edgecolor=ORANGE,s=65,zorder=5)
            if not full:
                ax.axvspan(.1034557,.42,color=BLUE,alpha=.035)
        ax.axvline(0,color=".65",lw=.7)
        ax.set_xlim(-.025,.94 if full else .43)
        ax.set_ylim(0,105)
        ax.set_yticks(range(0,101,20))
        ax.set_title(title)
        ax.set_xlabel("Increase in log-perplexity")
    axes[0].set_ylabel("TPR at 1% FPR (%)")
    handles,labels=axes[0].get_legend_handles_labels()
    fig.legend(handles,labels,loc="outside lower center",ncol=len(labels),frameon=False)
    save(fig,"strength_sweeps" if full else "detection_quality")

if __name__=="__main__":
    plot()
