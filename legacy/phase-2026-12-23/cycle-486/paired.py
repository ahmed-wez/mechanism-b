"""Quantify evaluation resampling error conditional on the fixed held-out glyph archive."""
import json
import numpy as np
import experiment as e

M=np.array(e.policies['private']['metric'])
cells=[]
labels=[(i,j) for match in (True,False) for i in range(6,10) for j in range(6,10) if (i==j)==match]
for (i,j),(_,x,y,target,_) in zip(labels,e.trials([6,7,8,9],4861)):
    z=e.estimates(x,y,M)
    losses={k:np.mean((a-target)**2,axis=1) for k,a in z.items()}
    dif=losses['private']-losses['X']
    cells.append(dict(i=i,j=j,delta=float(np.mean(dif)),se=float(np.std(dif,ddof=1)/np.sqrt(len(dif)))))
out={}
for match in (True,False):
    group=[c for c in cells if (c['i']==c['j'])==match]
    out[str(match)]=dict(delta=np.mean([c['delta'] for c in group]),
                         se=np.linalg.norm([c['se'] for c in group])/len(group),
                         favorable=sum(c['delta']<0 for c in group),cells=group)
(e.HERE/'paired.json').write_text(json.dumps(out,indent=2))
print([(a,v['delta'],v['se'],v['favorable']) for a,v in out.items()])
