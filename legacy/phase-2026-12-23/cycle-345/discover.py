"""Search for a scientific task where joint compilation beats independent skipping."""
from fork import data,observe,PLANS,compile_pair,F
from transmit import estimate,MENUS
import numpy as np
import sys,json
a,f=data(sys.argv[1])
rows=[]
for k in range(3):
    tr=a[f==k]; th=np.median(tr[:,:2,0],axis=0)
    cases=[]
    for j,menu in enumerate(MENUS):
        ids=estimate(tr,th,menu);ls=[observe(tr,th,menu,i,'dispatch') for i in ids]
        pp=PLANS[ids[1]]; prob=[]
        for bit in (0,1):
            m=F()
            for c in (0,1):
                key=(c,menu[c][pp[1+2*c+bit]])
                h,p=(l.get(key,0) for l in ls)
                m+=(F(h,h+p) if h+p else F(1,2))/2
            prob.append(m)
        pol=compile_pair(*prob)
        con={z:F(v) for z,v in pol['continue'].items()}
        cost=con['']+max(con['0'],con['1'])
        cases.append(dict(menu=j,probs=list(map(str,prob)),independent=str(2*abs(prob[0]-prob[1])),
                          joint=str(cost),savings=float(2*abs(prob[0]-prob[1])-cost),policy=pol))
    if k==0:
        selection=max(range(15),key=lambda j:cases[j]['savings'])
    rows.append(dict(chosen=selection,cases=cases))
print(json.dumps(rows,indent=2))
