"""Construct a stationary substitute by balancing error-vector flows across leaves."""
from fractions import Fraction as F
from collections import Counter
import json
from mandates import HERE,collect,rebuild,exact_physical_weights,assay
s=collect()[-1];a=rebuild(s['log'],'uniform_completion',s['votes']);tree=a.design()
law=exact_physical_weights().tolist();total=sum(law)
cert=json.loads((HERE/'inverse.json').read_text())['uniform_completion/target/unrestricted']['dual_decisions']
tables=[]
for (m,v,f,b),weight in cert:
    worlds=[i for i in range(256) if i&m==v];z=sum(law[i] for i in worlds)
    delta=Counter()
    for w in worlds:
        if not law[w]:continue
        p,mask=assay(tree,w);assert mask==m
        delta[w^f^b]+=F(law[w],z)
        delta[w^p]-=F(law[w],z)
    tables.append((z,F(str(weight)),delta,(p^f).bit_count()-b.bit_count()))
rate=min(F(z,total)/weight for z,weight,_,_ in tables)
mix=[rate*wt*total/z for z,wt,_,_ in tables]
assert all(sum(wt*d[e] for _,wt,d,_ in tables)==0 for e in range(256))
gain=F(2,3)*rate*sum(wt*F(diff,4) for _,wt,_,diff in tables)
print('overrides',mix,'cash per all services',gain,float(gain))
print('mean conditional errors invariant for every function of (cue,error mask)')
assert gain>0
# Complete-only witness: a direct pairing in which the private error set
# is stochastically smaller in the same cell for all increasing error losses.
from scipy.optimize import linprog
import numpy as np
q=json.loads((HERE/'inverse.json').read_text())['complete/target/monotone']['dual_decisions']
(m,v,f,b),_=q[0]
a=rebuild(s['log'],'complete',s['votes']);t=a.design()
old=Counter();new=Counter()
for w,n in enumerate(law):
    if n and w&m==v:
        p,mask=assay(t,w);assert m==mask
        old[w^p]+=n;new[w^f^b]+=n
edges=[(x,y) for x in new for y in old if x&y==x]
A=np.array([[x==i for x,y in edges] for i in new]+[[y==i for x,y in edges] for i in old],int)
rhs=list(new.values())+list(old.values())
r=linprog(np.zeros(len(edges)),A_eq=A,b_eq=rhs,bounds=(0,None),method='highs');assert r.success
flows=np.rint(r.x).astype(int);assert min(flows)>=0 and np.array_equal(A@flows,rhs)
print('complete-only cell',m,v,f,b,'fewer one bits',(p^f).bit_count()-b.bit_count(),'coupled pairs',sum(flows>0))
