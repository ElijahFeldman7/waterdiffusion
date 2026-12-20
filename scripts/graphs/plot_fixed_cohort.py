from plot_efficiency import *

if __name__=="__main__":
    fig,ax=plt.subplots(figsize=(3.4,2.5),layout="constrained")
    prefix_plot(ax,prefixes(QUALITY/"T0.5",METHODS,True))
    ax.legend(frameon=False)
    save(fig,"fixed_cohort")
