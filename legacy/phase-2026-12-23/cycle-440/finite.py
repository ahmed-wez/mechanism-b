"""Indivisible units share a regime, have independent panels, and pool only realized proceeds."""
from scipy.stats import binom
import numpy as np
from ecology import LIB,laws,TABLES,COST
plans,R,H,fp=LIB[3]
q=laws@((TABLES[:,1]==0)&(TABLES[:,4]==1));q/=q.sum()
def growth(n,k):
    # k units run policy 20, n-k use 24; all are funded for exactly one local probe.
    expected=[]
    for r in range(3):
        ph=R[20,r]-1+COST;pp=R[24,r]-1+COST
        count=np.convolve(binom.pmf(np.arange(k+1),k,ph),binom.pmf(np.arange(n-k+1),n-k,pp))
        expected.append(count@np.log(1-COST+np.arange(n+1)/n))
    return q@expected
first=None
for n in range(1,129):
    h,p=growth(n,n),growth(n,0)
    if h>p+1e-12:
        first=n
        scores=[growth(n,k) for k in range(n+1)]
        print('first reversal',n,'H,P,best two-plan allocation, H units',h,p,max(scores),np.argmax(scores))
        break
assert first is not None
for n in (1,first-1,first):
    print('units and pure log gap H minus P',n,growth(n,n)-growth(n,0))
from itertools import combinations_with_replacement,product
groups=np.array(list(combinations_with_replacement(range(len(plans)),3)))
cost=np.array([COST*(p[0]>=0) for p in plans])
acc=R-1+cost[:,None]
total=np.zeros(len(groups))
for bits in product((0,1),repeat=3):
    mass=np.ones((len(groups),3))
    for col,ans in enumerate(bits):
        probs=acc[groups[:,col]]
        mass*=probs if ans else 1-probs
    total+=(mass@q)*np.log(1-cost[groups].mean(axis=1)+sum(bits)/3)
print('all funded triples',len(groups),'optimal triple, growth',groups[total.argmax()],total.max())
assert abs(total.max()-growth(3,2))<1e-10
