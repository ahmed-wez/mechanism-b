"""Reconstruct published arm totals and bound incremental contribution."""
from fractions import Fraction as F
from itertools import product
from pathlib import Path
import json
import numpy as np
from scipy.optimize import linprog
from scipy.stats import fisher_exact

published={'purpose':(845,[806,750,456]),'neutral':(798,[762,706,371]),'discard':(828,[723,696,343])}
def counts(n,rates):
    rows=[]
    for rate in rates:
        feasible=[k for k in range(n+1) if abs(F(k,n)-F(rate,1000))<=F(1,2000)]
        assert len(feasible)==1
        rows.extend(feasible)
    return rows

def bound(a,b,r):
    remaining=1-r
    return max(0,a-r)-min(b,remaining),min(a,remaining)-max(0,b-r)

def verify(a,b,r):
    states=list(product(range(2),repeat=3))
    A=np.array([[1,h,p,o] for h,p,o in states]).T
    gain=np.array([(h-p)*(1-o) for h,p,o in states])
    fits=[]
    for sign in [1,-1]:
        lp=linprog(sign*gain,A_eq=A,b_eq=list(map(float,[1,a,b,r])),bounds=(0,None))
        assert lp.success
        law=[F(float(k)).limit_denominator(100000000) for k in lp.x]
        for i,x in enumerate([1,a,b,r]):
            assert sum(k*int(y) for k,y in zip(law,A[i]))==x
        fits.append((sum(k*int(v) for k,v in zip(law,gain)),[str(k) for k in law]))
    assert tuple(f[0] for f in fits)==bound(a,b,r)
    return [x[1] for x in fits]

def main():
    arm={k:counts(*v) for k,v in published.items()}
    out={'counts':arm,'thresholds':{}}
    for i,level in enumerate([1,2,5]):
        ka,kb=arm['purpose'][i],arm['neutral'][i]
        a,b=F(ka,845),F(kb,798)
        rates=[0,a-b,F(1,10),F(1,2),1]
        rows=[]
        for r in rates:
            lo,hi=bound(a,b,r)
            rows.append(dict(outside=str(r),bounds=list(map(str,[lo,hi])),witness=verify(a,b,r)))
        test=fisher_exact([[ka,845-ka],[kb,798-kb]])
        out['thresholds'][level]=dict(raw_delta=str(a-b),p_two_sided=test.pvalue,rows=rows)
        print(level,ka,kb,float(a-b),test.pvalue,tuple(float(x) for x in bound(a,b,F(1,10))))
    Path('access.json').write_text(json.dumps(out,indent=2)+'\n')
if __name__=='__main__':main()
