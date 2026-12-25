"""Independent absorbed path counting for finite archives, with exact rational weights."""
from collections import defaultdict
from fractions import Fraction as F
from math import comb,isclose,log,floor
import json
def mean_products(weights):
    avg=[F(1)]
    for n,w in enumerate(weights,1):
        old=avg+[F(0)]
        avg=[F(n-i,n)*old[i]+(F(i,n)*w*old[i-1] if i else 0) for i in range(n+1)]
    return avg

def finite_check(events,k,g):
    pos=[g**cost for cost,h in events if h];neg=[g**cost for cost,h in events if not h]
    a,b=mean_products(pos),mean_products(neg);N=len(events)
    alive={(0,0):F(1)};total=F(0)
    for t in range(N):
        nxt=defaultdict(F)
        for (i,j),mass in alive.items():
            for x,y,remaining in [(i+1,j,len(pos)-i),(i,j+1,len(neg)-j)]:
                if not remaining:continue
                m=mass*remaining/(N-t)
                if x-y==k:total+=m*a[x]*b[y]
                else:nxt[x,y]+=m
        alive=nxt
    return total
r=json.load(open('results.json'))
for grp in r['groups']:
    for k,vals in grp['probabilities'].items():
        for g,name in [(F(49,50),'finite_discount'),(F(1),'finite_lifetime')]:
            exact=finite_check(grp['events'],int(k),g)
            assert isclose(float(exact),vals[name],rel_tol=1e-11,abs_tol=1e-13)
        # Iterate the infinite-law first-passage recursion from zero; for unit
        # discount verify the explicit min(1,p/(1-p)) formula separately.
        ev=grp['events'];A=sum(.98**c*h for c,h in ev)/len(ev);B=sum(.98**c*(1-h) for c,h in ev)/len(ev)
        a=0.
        for _ in range(1000):a=A+B*a*a
        p=grp['confirmed']/grp['n']
        assert isclose(a**int(k),vals['iid_discount'])
        assert isclose(min(1,p/(1-p))**int(k),vals['iid_lifetime'])
print('All 24 finite-archive values matched exact rational absorbing-path calculations. All 24 replenished-law values matched an independent recurrence or hitting-probability formula.')
