"""Pairwise consent on two issued offers. Fixed total offer histogram in every pair."""
from fractions import Fraction as F
from itertools import product
from pathlib import Path
import json
from scipy.optimize import linprog
from learn import Y,P,partition,score
from incentives import robust
out={}
for name,col in [('deliberate',1),('random',2)]:
    rows=[(r[0],r[col]) for r in json.loads((P/'counts.json').read_text()) if r[col]]
    n=sum(c for _,c in rows); denom=64*n*n
    totals=[0]*5
    for (a,na),(b,nb) in product(rows,repeat=2):
        for i,j in product(range(8),repeat=2):
            if i==j:continue
            old=a[i]*(1000-Y[i])+b[j]*(1000-Y[j])
            new=a[j]*(1000-Y[j])+b[i]*(1000-Y[i])
            must=a[j] and b[i] and not a[i] and not b[j]
            can=a[j] and b[i]
            delta=new-old
            if can:assert delta>=0
            for k,value in enumerate((must,must*delta,can*delta,max(0,delta),must*(Y[i]+Y[j]))):
                totals[k]+=na*nb*value
    out[name]=dict(zip(('required_swap_probability','founder_lower_per_pair','founder_upper_per_pair',
                        'perfect_read_private_per_pair','recipient_points_required_swaps_per_pair'),
                       [str(F(t,denom)) for t in totals]))
    for probe in range(8):
        sizes,rates=partition(rows,probe); h=F(sizes[1],n)
        coef=[float((1000-y)*h*(1-h)*(rates[1][i]-rates[0][i])) for i,y in enumerate(Y)]
        bounds=[(0 if rates[1][i]>0 else float(-1/(8*(1-h))),0 if rates[0][i]>0 else float(1/(8*h))) for i in range(8)]
        lp=linprog([-c for c in coef],A_eq=[[1]*8],b_eq=[0],bounds=bounds)
        assert lp.success and abs(float(robust(rows,probe)[1])+lp.fun)<1e-8
(P/'swap.json').write_text(json.dumps(out,indent=2)+'\n')
for name,r in out.items():print(name,{k:round(float(F(v)),3) for k,v in r.items()})
