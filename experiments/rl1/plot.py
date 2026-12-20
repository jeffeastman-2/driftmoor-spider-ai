import os
from pathlib import Path
import csv
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
root=Path(os.environ.get('RL1_OUT',Path(__file__).resolve().parent/'runs')).expanduser().resolve()
data=list(csv.DictReader((root/'paired.csv').open()))
fig,axes=plt.subplots(1,2,figsize=(10,5.6),sharex=True,layout='constrained')
for ax,rows,title in zip(axes,[data[:10],data[10:]],['Historical seeds','Fresh seeds']):
    for i,r in enumerate(rows):
        a,c=int(r['v4']),int(r['ppo'])
        ax.plot([a,c],[i,i],color='#bcc3cf',lw=2)
        ax.scatter(a,i,s=68,color='white',edgecolors='#354358',lw=1.8,zorder=3,label='Original v4' if not i else None)
        ax.scatter(c,i,s=22,color='#00796b',zorder=4,label='RL-1' if not i else None)
        ax.text(1.01,i,f'{a} → {c}',transform=ax.get_yaxis_transform(),va='center',fontsize=9)
    ax.set_yticks(range(10),[r['seed'] for r in rows])
    ax.invert_yaxis()
    ax.set_xlim(-4,max(int(r[k]) for r in data for k in ('v4','ppo'))+5)
    ax.grid(axis='x',color='#e5e8ea')
    ax.set_axisbelow(True)
    ax.tick_params(length=0,pad=5)
    ax.set_title(title,loc='left',pad=12,weight='bold')
    ax.spines[:].set_visible(False)
axes[0].legend(loc='lower center',bbox_to_anchor=(.5,-.18),ncol=2,frameon=False)
fig.suptitle('Living spiders at turn 1,000',fontsize=17)
fig.savefig(root/'populations.png',dpi=165)
