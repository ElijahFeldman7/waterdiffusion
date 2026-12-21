from paper_style import *
from prefix_data import prefixes

FULL_X = 265  # Position of the full-response point, set apart from the prefix lengths.


def length_axis(ax, lengths, counts, full_n=None):
    """Shared styling for the detection-by-length plots in the appendix."""
    ticks = list(lengths)
    # A fixed cohort has the same n everywhere; the caption states it once instead.
    labels = ([str(l) for l in lengths] if len(set(counts)) == 1 and full_n is None
              else [f"{l}\n$n={n}$" for l, n in zip(lengths, counts)])
    if full_n is not None:
        ax.axvline(232, color=".85", lw=.7, zorder=0)
        ticks.append(FULL_X)
        labels.append(f"Full (≤300)\n$n={full_n}$")
    ax.set_xticks(ticks, labels)
    ax.set_xlim(35, FULL_X + 15 if full_n is not None else 215)
    ax.set_ylim(0, 103)
    ax.set_yticks(range(0, 101, 20))
    ax.grid(axis="y", color=".93", lw=.6)
    ax.set_axisbelow(True)
    ax.set_xlabel("Observed tokens")
    ax.set_ylabel("TPR at 1% FPR (%)")


if __name__=="__main__":
    methods=["zurich:delta=2","joint:delta=2,order=2,shuffle=1","joint:delta=2,order=2"]
    data=prefixes(SCHED,methods)
    print(data)
    lengths,counts,values=zip(*data)
    fig,ax=plt.subplots(figsize=(3.8,2.6),layout="constrained")
    summary=pd.read_csv(SCHED/"summary.csv").set_index("method")
    styles=[(BLUE,"o","Confidence"),(GRAY,"s","Shuffled"),(ORANGE,"D","Score-guided")]
    for i,(color,marker,label) in reversed(list(enumerate(styles))):
        ax.plot(lengths,np.asarray(values)[:,i],color=color,marker=marker,lw=1.2,ms=4.5,label=label)
        ax.plot(FULL_X,100*summary.loc[methods[i],"tpr"],color=color,marker=marker,ms=4.5,ls="none")
    length_axis(ax,lengths,counts,full_n=80)
    ax.legend(frameon=False,loc="upper left",title="Scheduler",title_fontsize=7,alignment="left")
    save(fig,"scheduler_prefix")
