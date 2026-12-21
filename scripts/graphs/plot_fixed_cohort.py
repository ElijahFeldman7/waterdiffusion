from paper_style import *
from prefix_data import prefixes
from plot_efficiency import METHODS
from plot_scheduler_prefix import length_axis

if __name__=="__main__":
    data=prefixes(QUALITY/"T0.5",METHODS,True)
    print(data)
    lengths,counts,values=zip(*data)
    fig,ax=plt.subplots(figsize=(3.8,2.6),layout="constrained")
    for i,(color,marker,label) in enumerate([(ORANGE,"D","JOLT"),(PURPLE,"^","dgMARK 5-beam")]):
        y=np.asarray(values)[:,i]
        ax.plot(lengths,y,color=color,marker=marker,lw=1.2,ms=4.5,label=label)
        for x,v in zip(lengths,y):
            ax.annotate(f"{v:.1f}",(x,v),xytext=(0,-11 if i==0 else 6),textcoords="offset points",
                        ha="center",fontsize=6.5,color=color)
    length_axis(ax,lengths,counts)
    ax.legend(frameon=False,loc="lower right")
    save(fig,"fixed_cohort")
