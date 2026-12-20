from paper_style import *

if __name__=="__main__":
    df=pd.read_csv(SCHED/"replay_summary.csv")
    fig,axes=plt.subplots(1,2,figsize=(6.4,2.2),sharey=True,layout="constrained")
    for ax,scope,title in zip(axes,["phase","block_phase"],["Whole generation","Within block"]):
        for arm,color,marker,label in [("order_2",ORANGE,"D","Score-guided"),("shuffled_2",GRAY,"o","Shuffled")]:
            g=df[(df.delta==2)&(df.phase_scope==scope)&(df.arm==arm)].set_index("phase").loc[["early","middle","late"]]
            ax.plot(range(3),g.energy_vs_confidence_per_commit,color=color,marker=marker,label=label)
        ax.set_xticks(range(3),["Early","Middle","Late"])
        ax.set_title(title)
    axes[0].set_ylabel("Green-energy gain per commit")
    axes[1].legend(frameon=False)
    save(fig,"scheduler_diagnostics")
