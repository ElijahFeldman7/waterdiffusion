from paper_style import *
from prefix_data import prefixes

if __name__=="__main__":
    methods=["zurich:delta=2","joint:delta=2,order=2,shuffle=1","joint:delta=2,order=2"]
    data=prefixes(SCHED,methods)
    print(data)
    lengths,counts,values=zip(*data)
    fig,ax=plt.subplots(figsize=(3.4,2.4),layout="constrained")
    summary=pd.read_csv(SCHED/"summary.csv").set_index("method")
    for i,(color,marker,label) in enumerate([(BLUE,"o","Confidence"),(GRAY,"s","Shuffled"),(ORANGE,"D","Score-guided")]):
        ax.plot(lengths,np.asarray(values)[:,i],color=color,marker=marker,label=label)
        ax.scatter(265,100*summary.loc[methods[i],"tpr"],color=color,marker=marker)
    ax.axvline(230,color=".8",lw=.6)
    ax.set_xticks([*lengths,265],[*[f"{l}\n$n={n}$" for l,n in zip(lengths,counts)],"Full\n$n=80$"])
    ax.set_xlabel("Observed tokens")
    ax.set_ylabel("TPR at 1% FPR (%)")
    ax.set_ylim(0,100)
    ax.legend(frameon=False)
    save(fig,"scheduler_prefix")
