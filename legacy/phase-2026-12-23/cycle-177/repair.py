"""Learn the minimum expected diagnostic cost of repairing a transferred pulse dictionary."""
from functools import lru_cache
from itertools import product
from pathlib import Path
from fractions import Fraction as F
import json
from instrument import LAY,X,rig,recipe
swaps=[tuple(i if i not in (a,b) else a+b-i for i in range(3)) for a,b in [(0,1),(0,2),(1,2)]]
def run():
    record=json.loads(Path('calibration.json').read_text())
    source=next(v for v in record.values() if tuple(v['routes'])==(1,2,0))
    handoff=bytes(source['routes']);inherited=list(handoff)
    variants=[inherited]+[[s[i] for i in inherited] for s in swaps]
    worlds=list(product(range(6),range(4)));weight=[9 if d==0 else 1 for _,d in worlds]
    ref=[[rig(LAY[l],variants[d],x,0,q) for x,q in product(X,range(3))] for l,d in worlds]
    @lru_cache(None)
    def optimal(ids):
        if len({worlds[i][1] for i in ids})==1:return 0,None
        best=None
        for query in range(24):
            groups={}
            for i in ids:groups.setdefault(ref[i][query],[]).append(i)
            if len(groups)==1:continue
            value=sum(weight[i] for i in ids)+sum(optimal(tuple(v))[0] for v in groups.values())
            if best is None or value<best[0]:best=value,query
        assert best is not None
        return best
    ids0=tuple(range(24));counts={};loss=[0,0];den=0;welfare=[0,0,0,0]
    for t,(l,d) in enumerate(worlds):
        ids=ids0;panels=0
        while (query:=optimal(ids)[1]) is not None:
            ids=tuple(i for i in ids if ref[i][query]==ref[t][query]);panels+=1
        assert len({worlds[i][1] for i in ids})==1
        fixed=variants[worlds[ids[0]][1]]
        counts[panels]=counts.get(panels,0)+weight[t]
        for x in X:
            for n,route in enumerate([inherited,fixed]):
                base,q=recipe(route,x)
                y,m=rig(LAY[l],variants[d],x,base,q)
                loss[n]+=weight[t]*sum(a!=b for a,b in zip(y,m))
            den+=3*weight[t]
    exp=F(optimal(ids0)[0],sum(weight))
    assert exp==sum(F(k*v,sum(weight)) for k,v in counts.items())
    assert loss[1]==0
    out=dict(handoff_bytes=len(handoff),correct_stale=str(1-F(loss[0],den)),
             correct_repaired=str(1-F(loss[1],den)),optimal_panels=str(exp),depth_masses=counts,
             total_mass=sum(weight),first_query=divmod(optimal(ids0)[1],3))
    Path('repair.json').write_text(json.dumps(out,indent=2));print(out)
if __name__=='__main__':run()
