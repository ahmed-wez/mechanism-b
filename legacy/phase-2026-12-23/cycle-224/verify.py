"""Independent bounded-depth feasibility search and exact beneficiary-choice bounds."""
import json
from itertools import product
from functools import lru_cache
from fractions import Fraction as F
from handoff import P,Y,test,train,worlds
r=json.loads((P/'rules.json').read_text())
def output(t,w):
    if 'offer' in t:return t['offer']
    return output(t['next'][worlds[w][t['q']]],w)
@lru_cache(None)
def possible(pool,early,late,branch=-1):
    if branch==-1 and not early:
        return all(possible(pool,0,late,k) for k in range(2))
    if branch>=0 and len({output(r[branch],w) for w in pool})<=1:return True
    if not (early or late):return False
    for j in range(8):
        bins=tuple(tuple(w for w in pool if worlds[w][j]==v) for v in (0,1))
        if all(bins) and all(possible(q,max(0,early-1),late if early else late-1,branch) for q in bins):return True
    return False
root=tuple(range(256))
for b,k in enumerate([4,2,0]):
    assert possible(root,k,b)
    if k:assert not possible(root,k-1,b)
red=json.loads((P/'redesign.json').read_text())
t=next(row['private_tree'] for row in red['fixed_root_results'] if row['preserves'])
out={}
for name,weights in [('training',train),('heldout',test)]:
    base=lower=upper=oracle=0; refused=0
    for w,n in weights.items():
        s=worlds[w];a=output(r[1],w);b=output(t,w)
        f=(1000-Y[a])*s[a];c=(1000-Y[b])*s[b]
        options=[value for value,yes in [(f,s[a]),(c,s[b])] if yes] or [0]
        base+=n*f;lower+=n*min(options);upper+=n*max(options)
        if not s[a]:
            refused+=n
            oracle+=n*max([1000-Y[j] for j,yes in enumerate(s) if yes] or [0])
    out[name]=dict(refused=refused,oracle_increment=str(F(oracle,sum(weights.values()))),
                   base=str(F(base,sum(weights.values()))),founder_range=[str(F(z,sum(weights.values()))) for z in (lower,upper)])
(P/'consent.json').write_text(json.dumps(out,indent=2)+'\n')
print(out)
