from paper_style import *
from prefix_data import prefixes

METHODS=["joint:delta=4,order=2","dgmark:beam=5"]

def prefix_plot(ax, data, full=False):
    lengths, counts, values = zip(*data)
    for i,(color,marker,label) in enumerate([(ORANGE,"D","JOLT"),(PURPLE,"^","dgMARK 5-beam")]):
        ax.plot(lengths,np.asarray(values)[:,i],marker=marker,color=color,label=label)
        if full:
            ax.scatter(265 + (2 if i else -2),97.5,marker=marker,color=color,zorder=3+i,facecolors="none" if i else color)
    ticks=list(lengths)
    labels=[f"{l}\n$n={n}$" for l,n in zip(lengths,counts)]
    if full:
        ax.axvline(230,color=".8",lw=.6)
        ticks.append(265)
        labels.append("Full\n$n=200$")
    ax.set_xticks(ticks,labels)
    ax.set_ylim(0,105)
    ax.set_ylabel("TPR at 1% FPR (%)")
    ax.set_xlabel("Observed tokens")

def main():
    df=records(QUALITY/"T0.5")
    a,b=[df[df.method==m].set_index("pid") for m in METHODS]
    pair=a.join(b,lsuffix="_a",rsuffix="_b",how="inner")
    assert (pair.gpu_name_a==pair.gpu_name_b).all()
    fig,axes=plt.subplots(1,2,figsize=(6.4,2.65),layout="constrained")
    ax=axes[0]
    for y,(gpu,g) in enumerate(pair.groupby("gpu_name_a")):
        x=g[["gen_time_a","gen_time_b"]].mean().to_numpy()
        ax.plot(x,[y,y],color=".65",lw=1)
        for val,color,marker in zip(x,[ORANGE,PURPLE],["D","^"]):
            ax.scatter(val,y,color=color,marker=marker)
        rng=np.random.default_rng(42)
        sampled=g[["gen_time_a","gen_time_b"]].to_numpy()[rng.integers(len(g),size=(10000,len(g)))].mean(axis=1)
        lo,hi=np.quantile(sampled[:,1]/sampled[:,0],[.025,.975])
        print(gpu,len(g),x,x[1]/x[0],lo,hi)
        ax.text(103,y,f"{x[1]/x[0]:.2f}×",ha="right",va="center")
        ax.text(x.mean(),y-.18,f"{x[0]:.2f} → {x[1]:.2f} s",ha="center",fontsize=7)
        ax.text(2,y+.18,f"$n={len(g)}$",fontsize=7)
    ax.set_yticks([0,1],["A100 40GB","L40S"])
    ax.set_ylim(1.55,-.55)
    ax.set_xlim(0,110)
    ax.set_xlabel("Mean seconds per response")
    ax.set_title("(a) Inference time")
    data=prefixes(QUALITY/"T0.5",METHODS)
    print(data)
    prefix_plot(axes[1],data,True)
    axes[1].set_title("(b) Detection by observed length")
    for val,color,dy in [(data[0][2][0],ORANGE,-12),(data[0][2][1],PURPLE,6)]:
        axes[1].annotate(f"{val:.1f}%",(50,val),xytext=(5,dy),textcoords="offset points",color=color,fontsize=7)
    handles,labels=axes[1].get_legend_handles_labels()
    fig.legend(handles,labels,loc="outside lower center",ncol=2,frameon=False)
    save(fig,"efficiency")

if __name__=="__main__":
    main()
