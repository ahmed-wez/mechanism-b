"""Independent root certificate: enumerate depth-two designs at the claimed value."""
from selection import HERE, Scientist, commission
from fractions import Fraction
from itertools import product
import json
import numpy as np
rows=json.loads((HERE/'results.json').read_text())['rows']
s=Scientist()
for i in range(2):
    commission(s,i,17001+i)
    s,_=s.build()
native=s.design()
w=np.array([1+256*s.archive.get(i,0) for i in range(256)])
for name,row in rows.items():
    value=Fraction(row['fitted']['lifetime'])*20
    n,d=value.as_integer_ratio()
    costs={}
    masses={}
    for mask in range(256):
        if mask.bit_count()>2:continue
        for v in set(i&mask for i in range(256)):
            candidates=[i for i in range(256) if i&mask==v]
            wt=w[candidates]
            mass=int(sum(wt))
            masses[mask,v]=mass
            dist=np.array([[(a^i).bit_count() for i in candidates] for a in range(256)])
            loss=dist@wt
            # Lowest integer among all forecast minimizers is bitwise majority with ties zero.
            pred=int(np.argmin(loss))
            best=0
            for flip,k in ((0,1),(255,2)):
                opts=[pred^flip] if name in ('native','probe_only') else range(256)
                scores=[d*(20*(8*mass-int(loss[pred]))+5*(8-a.bit_count())*mass)+n*int(wt[dist[a^flip]<=2].sum()) for a in opts]
                best+=k*max(scores)
            costs[mask,v]=best
    frozen=name in ('native','override')
    def choices(m,v):
        return [native(m,v,2-m.bit_count())[1]] if frozen else [-1]+[i for i in range(8) if not m & (1<<i)]
    scores=[]
    for first in choices(0,0):
        if first==-1:
            scores.append(costs[0,0]);continue
        mask=1<<first
        for l,r in product(choices(mask,0),choices(mask,mask)):
            value_score=-9*d*masses[0,0]
            for v,site in [(0,l),(mask,r)]:
                if site==-1:value_score+=costs[mask,v]
                else:
                    b=1<<site
                    value_score+=costs[mask|b,v]+costs[mask|b,v|b]-9*d*masses[mask,v]
            scores.append(value_score)
    assert max(scores)==3*int(sum(w))*n
    print(name,len(scores),'designs: exact optimality certificate passed')
