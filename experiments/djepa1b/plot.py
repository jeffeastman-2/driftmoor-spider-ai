"""Plot both target masks. Run after report."""
import csv
import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt
from experiments.djepa1b.run import OUT,HORIZONS

def main():
    root=OUT/'report'
    with (root/'summary.csv').open() as f:
        rows=list(csv.DictReader(f))
    fig,axes=plt.subplots(2,3,figsize=(11,6.6))
    for axrow,mode in zip(axes,['predictive','hybrid']):
        for ax,(metric,label) in zip(axrow,[('established','Established out of 30'),('death_ap','Death forecast AP'),('feed_ap','Feeding forecast AP')]):
            for mask,color,style,key in [('natural','#006461','o-','All eligible starts'),('matched','#bd511c','s--','Same starts at every horizon')]:
                values=[float(r[metric]) for r in rows if r['mode']==mode and r['regime']==mask]
                ax.plot(range(4),values,style,color=color,lw=2,markersize=6,markerfacecolor='white' if mask=='matched' else color,label=key)
            ax.set_xticks(range(4),HORIZONS)
            ax.set_title(label,fontsize=11,pad=10,loc='left')
            ax.grid(axis='y',alpha=.2)
            ax.spines[['top','right','left']].set_visible(False)
            ax.tick_params(length=0,pad=6)
            if metric=='established':
                ax.set_ylabel(mode.capitalize(),weight='bold',labelpad=15)
                ax.set_ylim(-.5,max(10,max(int(r[metric]) for r in rows)+1))
            if mode=='hybrid':ax.set_xlabel('Target horizon (turns)')
    fig.subplots_adjust(left=.08,right=.975,top=.82,bottom=.15,wspace=.30,hspace=.52)
    fig.text(.05,.945,'dJEPA-1B   /   Predicting farther ahead',weight='bold',fontsize=17)
    handles,labels=axes[0,0].get_legend_handles_labels()
    fig.legend(handles,labels,loc='upper left',bbox_to_anchor=(.04,.935),frameon=False,ncol=2)
    fig.text(.05,.025,'Forecast panels use separate scales. AP = average precision over the same ten-turn event window. Both masks coincide at 25 turns.',fontsize=9)
    fig.savefig(root/'horizons.png',dpi=150)

if __name__=='__main__':main()
