"""Direct enumeration of recipient orderings, menus and all frontier plans."""
from itertools import product,combinations,permutations
import sys,json
import numpy as np
from revision import load
ys,_,_=load(sys.argv[1]); r=json.load(open('results.json'))
edges=[(3,4),(3,5),(4,5)]
vectors=list(product((0,.5,1),repeat=3))
def returns(row,v):
    return tuple(sum((1-x)*fn(row[i])+x*fn(row[j]) for (i,j),x in zip(edges,v))/3
                 for fn in (float,lambda a:abs(a-3)))
def checkmenu(y,ids):
    totals=[]
    for row in y:
        default=returns(row,vectors[r['base']])[0]
        a,b=max((returns(row,vectors[i]) for i in ids),key=lambda v:(v[0],-v[1]))
        totals.append([max(a,default),b if a>default+1e-12 else 0,int(a>default+1e-12)])
    return np.mean(totals,axis=0)
for name,choice in r['child'].items():
    assert np.allclose(checkmenu(ys[2],choice['ids']),r['test'][name]['voluntary'])
det=[j for j,v in enumerate(vectors) if .5 not in v]
def cover(y):
    v=np.array([[returns(row,vectors[i])[0] for i in det] for row in y])
    return np.isclose(v,v.max(1)[:,None])
def minimal(target):
    for n in range(8):
        for group in combinations([i for i in det if i!=r['base']],n):
            covered=target[:,[det.index(i) for i in [r['base'],*group]]].any(1)
            if all(covered):return group
train=cover(ys[0]);test=cover(ys[2]);new=minimal(train)
all_ranks=np.array([[0,0,0,*p] for p in permutations((1,2,3))])
assert len(minimal(cover(all_ranks)))==5
held=float(test[:,[det.index(i) for i in [r['base'],*new]]].any(1).mean())
# Fresh two-item service: the always-offer-other rule with veto.
m=ys[2][:,[4,5]]
base=int(np.argmax(ys[0][:,[4,5]].mean(0)))
other=1-base;yes=m[:,other]>m[:,base]
print(json.dumps(dict(train_min_offers=new,test_min_offers=minimal(test),train_menu_test_coverage=held,
    universal_offers=5,offer_other_rating=float(m.max(1).mean()),offer_other_accept=float(yes.mean()),
    offer_other_founder=float(np.mean(yes*abs(m[:,other]-3)))),indent=2))
