from paper_style import *

if __name__=="__main__":
    df=pd.read_csv(RUN/"temperature/summary.csv")
    paired=pd.read_csv(RUN/"temperature/paired.csv")
    paired=paired[paired.right=="zurich:delta=2"].sort_values("temperature")
    x=np.array([0,1.4,2.4,3.4])
    fig,axes=plt.subplots(1,3,figsize=(6.4,2.3),layout="constrained")
    for method,color,marker,label in [("joint:delta=2,order=1",ORANGE,"D","JOLT"),("zurich:delta=2",BLUE,"o","JOLT-confidence")]:
        g=df[df.method==method].sort_values("temperature")
        axes[0].scatter(x,100*g.tpr,color=color,marker=marker,label=label)
        axes[0].plot(x[1:],100*g.tpr.iloc[1:],color=color)
        if label=="JOLT":
            axes[2].scatter(x,100*g.commit_slots_replaced,color=color,marker=marker)
            axes[2].plot(x[1:],100*g.commit_slots_replaced.iloc[1:],color=color)
    axes[1].errorbar(x,100*paired.tpr_difference,yerr=100*np.vstack([paired.tpr_difference-paired.tpr_lo,paired.tpr_hi-paired.tpr_difference]),fmt="D",color=ORANGE,capsize=2)
    axes[1].plot(x[1:],100*paired.tpr_difference.iloc[1:],color=ORANGE)
    for ax,label in zip(axes,["TPR (%)","TPR difference (pp)","Commit slots replaced (%)"]):
        ax.set_xticks(x,["Greedy","0.3","0.5","0.7"],fontsize=7)
        ax.set_ylabel(label)
    axes[0].set_ylim(0,100)
    axes[1].axhline(0,color=".7",lw=.7)
    axes[0].legend(frameon=False)
    save(fig,"temperature_sensitivity")
