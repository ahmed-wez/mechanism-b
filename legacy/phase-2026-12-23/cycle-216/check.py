"""Independent enumeration of terminal laws and two-step upstream experiment."""
import itertools,json
from pathlib import Path
from collections import Counter
import numpy as np
p=Path(__file__).parent
res=json.loads((p/'results.json').read_text())
v=[-10,-5,5,10];counts=Counter();pay=cost=0
for w in itertools.product(v,repeat=8):
    best=-11;which=None
    for i,val in enumerate(w):
        if val>best:best,which=val,i
        if best==10:break
    counts[which]+=1;pay+=best;cost+=i+1
q=np.array([counts[i]/4**8 for i in range(8)])
assert np.allclose(q,res['exact_weights'])
mass=q.reshape(4,2).sum(1)
score=lambda x:float(mass@sorted(x,reverse=True))
after={}
for first in v:
    stop=score([first,0,0,0])
    same=np.mean([score([first+x,0,0,0]) for x in v])-1
    other=np.mean([score([first,x,0,0]) for x in v])-1
    after[first]=dict(stop=stop,same=same,other=other)
value=np.mean([max(a.values()) for a in after.values()])-1
assert abs(value-res['exact_prior_net_gain'])<1e-9
out=dict(worlds=4**8,net_prior=(pay-cost)/4**8,expected_work=cost/4**8,after=after,investigator_gain=value)
(p/'check.json').write_text(json.dumps(out,indent=2)+'\n');print(out)
# Independent selective-offer replay over all subsets of unknown leaves that could
# pay ten. A combinatorial argument replaces explicit permutation of all eight leaves.
import sys,hashlib
sys.path.insert(0,str(p.parent/'cycle-215'))
from records import records
leaves=(3,4,7,8,11,12,15,16)
trials=0;offers=0;savings=0;whole_gain=late_gain=late_chance=0
for pid,t,w in records(*sys.argv[1:]):
    if any(int(hashlib.sha256(str(x).encode()).hexdigest(),16)%2==0 for x in [pid,w]):continue
    trials+=1;k=dict(t['reveals'])
    good=[x for x in leaves if k.get(x)==10]
    if not good:continue
    early=lambda x:(1+4*((x-3)//4),2+4*((x-3)//4))
    expected=lambda x:sum(k.get(i,0) for i in early(x))
    actual=lambda x:sum(w[i] for i in early(x))
    unseen=[x for x in leaves if x not in k]
    v0=0
    for n in range(len(unseen)+1):
        for extras in itertools.combinations(unseen,n):
            choices=good+list(extras)
            v0+=.25**n*.75**(len(unseen)-n)*sum(map(expected,choices))/len(choices)
    high=max(map(expected,good))
    top=[x for x in leaves if w[x]==10]
    if high>v0+1e-9:
        offers+=1;savings+=9/(1+len(top))
        whole_gain+=np.mean([actual(x) for x in good if expected(x)==high])-np.mean(list(map(actual,top)))
    for inc in top:
        def diff(x):
            coeff=[int(j in early(x))-int(j in early(inc)) for j in range(17)]
            return sum(a*k[j] if j in k else -10*abs(a) for j,a in enumerate(coeff))
        x=max(good,key=lambda y:(diff(y),y))
        if diff(x)>0:
            late_gain+=(actual(x)-actual(inc))/len(top);late_chance+=1/len(top)
tm=json.loads((p/'timing.json').read_text())
assert np.allclose([offers,savings,whole_gain,late_gain,late_chance],[tm[k] for k in ('early_offers','early_private_gain','early_whole_gain','late_whole_gain','late_probability_mass')])
out.update(checked_trials=trials,checked_early_offers=offers)
(p/'check.json').write_text(json.dumps(out,indent=2)+'\n')
