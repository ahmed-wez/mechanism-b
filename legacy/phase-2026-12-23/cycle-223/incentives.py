"""Optimal one-bit offer menus under all utility scales consistent with the observed vetoes."""
from fractions import Fraction as F
from itertools import product
from pathlib import Path
import json
from learn import Y,P,partition,priority,score

def robust(rows,probe):
    sizes,rates=partition(rows,probe); n=sum(sizes); h=F(sizes[1],n)
    # Difference of conditional probabilities. An accepted outcome must not
    # become less likely under the truthful report for any admissible intensity.
    bounds=[]
    for i in range(8):
        a,b=rates[0][i]>0,rates[1][i]>0
        cap0=F(1,8)/(1-h); cap1=F(1,8)/h
        bounds.append((0 if b else -cap0,0 if a else cap1))
    # baseline uniform conditional laws; exact quota translates the difference
    # d into distributions: p1=1/8+(1-h)d, p0=1/8-h*d.
    # Actual lower bound from p1>=0 is -1/(8*(1-h)); upper from p0>=0 is 1/(8*h).
    ds=[lo for lo,hi in bounds]
    need=-sum(ds)
    for i in priority(rates,'founder'):
        extra=min(need,bounds[i][1]-ds[i])
        ds[i]+=extra;need-=extra
    assert need==0
    p0=[F(1,8)-h*d for d in ds];p1=[F(1,8)+(1-h)*d for d in ds]
    assert min(*p0,*p1)>=0 and sum(p0)==sum(p1)==1
    win=sum((1000-y)*h*(1-h)*ds[i]*(rates[1][i]-rates[0][i]) for i,y in enumerate(Y))
    return ds,win
def diagnosis(rows,probe,order):
    sizes,rates=partition(rows,probe); h=F(sizes[1],sum(sizes))
    rem=h; ys=[0]*8
    for i in order:ys[i]=min(F(1,8),rem);rem-=ys[i]
    diff=[j/h-(F(1,8)-j)/(1-h) for j in ys]
    vulnerable=0;cash=0;worst=F(0)
    for s,n in rows:
        direction=1 if s[probe] else -1
        if any(s[i] and d*direction<0 for i,d in enumerate(diff)):vulnerable+=n
        gain=-direction*sum(s[i]*y*d for i,(y,d) in enumerate(zip(Y,diff)))
        if gain>0:cash+=n
        worst=max(worst,gain)
    return dict(possible_misreport=vulnerable,points_proxy_misreport=cash,max_proxy_gain=str(worst))
table=json.loads((P/'counts.json').read_text())
rules=json.loads((P/'rules.json').read_text())
out={}
for name,col in [('deliberate',1),('random',2)]:
    rows=[(r[0],r[col]) for r in table if r[col]]
    out[name]={'robust_founder_premiums':[str(robust(rows,j)[1]) for j in range(8)],
               'diagnostics':{k:diagnosis(rows,r['probe'],r['order']) for k,r in rules.items()}}
    # Independent enumeration of all response vectors for a generic probe:
    # each alternative other than the probe can be accepted with either answer.
for j in range(8):
    for i in range(8):
        if i!=j:
            assert {s[j] for s in product(range(2),repeat=8) if s[i]}=={0,1}
(P/'incentives.json').write_text(json.dumps(out,indent=2)+'\n')
print(json.dumps(out))
