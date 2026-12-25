from pathlib import Path
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
ROOT=Path(__file__).resolve().parents[1]
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':11,'axes.spines.top':False,'axes.spines.right':False,'svg.fonttype':'none'})
blue,orange='#0072B2','#D55E00'
def save(fig,name):
 fig.tight_layout()
 for ext in ['png','svg']:fig.savefig(ROOT/'figures'/f'{name}.{ext}',dpi=220,bbox_inches='tight')
 plt.close(fig)
fig,axs=plt.subplots(1,3,figsize=(11,3.5))
for ax,values,title in zip(axs,[[23/32,21/32],[1/4,1/2],[9/40,3/40]],['Founder score','Protective score','Adverse approval probability']):
 ax.bar(['Pool later','Pool before\ndecision'],values,color=[orange,blue]);ax.set_ylim(0,max(values)*1.25);ax.set_title(title)
 for i,y in enumerate(values):ax.text(i,y+.01,f'{y:.3f}',ha='center')
fig.suptitle('T2-494 · Exact simulated collaboration comparison',y=1.04)
save(fig,'01_collaboration')
fig,ax=plt.subplots(figsize=(7,4))
x=np.linspace(1/3,1,200);ax.plot(100*x,100*np.maximum(0,(x-23/33)/10),color=blue,label='Sharp lower bound over all channels')
d=json.loads((ROOT/'results/cycle-498/designs.json').read_text())
for k,v in d.items():
 if k.endswith('-2'):ax.scatter(100*v['accuracy'],100*(v['founder_private']-v['founder_h']),color=orange,zorder=3)
ax.scatter([],[],color=orange,label='Emitted laboratory procedures')
ax.axvline(100*23/33,color='gray',ls=':',label='69.70% threshold');ax.set(xlim=(33,101),ylim=(0,3.4),xlabel='Regime identification accuracy (%)',ylabel='Founder gain from private control\n(percentage points)',title='T2-498 · Task-specific theoretical boundary');ax.legend(fontsize=9)
save(fig,'02_scientific_threshold')
fig,axs=plt.subplots(1,2,figsize=(10,4))
r=json.loads((ROOT/'results/cycle-499/results.json').read_text())
vals=[r['mse']['no_reads'],r['mse']['fixed'],r['mse']['mse']]
axs[0].bar(['No new read','Fixed pair','Learned pair'],vals,color=['#999999',blue,orange]);axs[0].set(ylim=(0,27),ylabel='Mean squared error in recorded level units',title='Spectrum reconstruction · 25 conditions')
for i,v in enumerate(vals):axs[0].text(i,v+.4,f'{v:.2f}',ha='center')
axs[1].scatter([1,-5],[r['mse']['mse']]*2,s=100,color=[blue,orange]);axs[1].set(xlim=(-6,2),ylim=(0,27),xlabel='Encoded criterion (layer balance)',ylabel='Same scientific reconstruction error',title='Constructed successor comparison')
axs[1].text(-5,22,'Private',ha='center');axs[1].text(1,22,'Protective',ha='center')
save(fig,'03_learning_and_objective')
fig,axs=plt.subplots(1,2,figsize=(10,4))
axs[0].bar(['Before update','After update'],[1,.25],color=[blue,orange]);axs[0].set(ylim=(0,1.15),ylabel='Squared prediction error',title='T2-500 · Exact update example')
axs[1].bar(['Before update','After update'],[.19,-.06],color=[blue,orange]);axs[1].axhline(0,color='black',lw=1);axs[1].set(ylim=(-.12,.25),ylabel='Encoded criterion (layer balance)',title='Same scientific update crosses the boundary')
save(fig,'04_learning_drift')
