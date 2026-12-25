"""Class-deletion and grade-stratified same-arm falsification check."""
import sys,json
import numpy as np
import pandas as pd
from audit import extreme

d=pd.read_csv(sys.argv[1]).query('Honors == 0').copy()
d['arm']=np.select([d.GPTBase==1,d.GPTTutor==1],['base','tutor'],'control')
g=d.groupby('Student ID').size()
x=d[d['Student ID'].isin(g[g==4].index)]
wt=x.Year.value_counts(normalize=True)
means=[]
for cl in sorted(x.Class.unique()):
    s=x[x.Class!=cl].groupby(['Year','arm'])[['Part2Tot','Part3Tot']].mean()
    diff=s.xs('base',level='arm')-s.xs('control',level='arm')
    means.append((diff.mul(wt,axis=0)).sum().tolist())
# Alphabetical alternating class halves. No causal contrast between these labels.
placebo=np.zeros(2)
for year,t in x.query('arm=="control"').groupby('Year'):
    classes=sorted(t.Class.unique())
    arms=[]
    for selected in (classes[::2],classes[1::2]):
        mat=t[t.Class.isin(selected)].pivot(index='Student ID',columns='Session',values=['Part2Tot','Part3Tot'])
        arms.append(mat.sort_index(axis=1).to_numpy().reshape(-1,2,4))
    delta=arms[0][:,None]-arms[1][None,:]
    ev=((delta[:,:,0,:]>1e-9)&(delta[:,:,1,:]<-1e-9)).any(axis=2)
    placebo+=wt[year]*np.array([1-extreme(~ev),extreme(ev)])
print(json.dumps(dict(class_deletion_min=np.min(means,axis=0).tolist(),class_deletion_max=np.max(means,axis=0).tolist(),same_control_arm_split=placebo.tolist(),
    completion={a:[z['Student ID'].nunique(),x[x.arm==a]['Student ID'].nunique()] for a,z in d.groupby('arm')}),indent=2))
