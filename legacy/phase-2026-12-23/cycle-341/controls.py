"""Rerun the complete two-stage search with the informative exam targets removed."""
import sys,json
import numpy as np
from lineage import Lab,data
def control(a,f,k,t,mode,rep):
    b=a.copy()
    labels=b[f==k,t+2,0]
    if mode=='mean':replacement=np.full(len(labels),labels.mean())
    else:replacement=np.random.default_rng(34100+1000*t+100*k+rep).permutation(labels)
    b[f==k,t+2,0]=replacement
    return Lab(b,f,k,t)
a,f=data(sys.argv[1])
rows=[]
for k in range(3):
    out={}
    for mode,count in [('mean',1),('shuffle',32)]:
        runs=[]
        for rep in range(count):
            p=control(a,f,k,0,mode,rep)
            c=control(a,f,k,1,mode,rep)
            weight,_=p.build()
            w,j=c.build()
            runs.append(dict(parent=weight,weight=w,inherited=c.assess(c.predict(weight,c.recipe(weight))),
                             renewed=c.assess(c.predict(w,j))))
        out[mode]=runs
    rows.append(out)
print(json.dumps(rows,indent=2))
