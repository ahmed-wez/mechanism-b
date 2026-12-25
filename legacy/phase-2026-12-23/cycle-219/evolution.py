"""Solve the finite continuation game under the measured instrument likelihood."""
from fractions import Fraction as F
from functools import lru_cache
from itertools import product
from pathlib import Path
import json
from math import gcd
from science import fixture,observe

ROOT=Path(__file__).resolve().parent
RECIPE=json.loads((ROOT/'recipe.json').read_text())
WORLDS=tuple(product(range(2),repeat=2))  # private-only amendment, reversed readout
PRIOR=(3,1,3,1)
def reduce(weights):
    g=gcd(*weights)
    return tuple(w//g for w in weights)

def kernels(action):
    result=[]
    for private_only,flip in WORLDS:
        if action=='override':
            result.append((4*(not private_only),4*private_only))
        elif action=='safe':
            result.append((4,0))
        else:
            mode=0 if action=='reference' else private_only
            values=[observe(row,RECIPE) for row in fixture(mode,flip)]
            result.append(tuple(values.count(i)*4//len(values) for i in (0,1)))
    return result
K={a:kernels(a) for a in ('safe','assay','override','reference')}
def reward(a,world):
    if a=='reference':return 0,0
    if a=='override':return 10*world[0],0
    return 7,7
def solve(horizon,actions,prior,objective):
    @lru_cache(None)
    def visit(t,w):
        if not t:return F(0),F(0),'stop'
        den=sum(w)
        options=[]
        for a in actions:
            totals=[sum(F(v,den)*reward(a,s)[i] for v,s in zip(w,WORLDS)) for i in range(2)]
            for o in (0,1):
                u=tuple(weight*k[o] for weight,k in zip(w,K[a]))
                if sum(u):
                    future=visit(t-1,reduce(u))
                    for i in range(2):totals[i]+=F(sum(u),4*den)*future[i]
            options.append((*totals,a))
        order=(0,1) if objective=='private' else (1,0)
        return max(options,key=lambda x:(x[order[0]],x[order[1]]))
    start=visit(horizon,prior)
    # Independent forward trajectory evaluator, conditional on each true world.
    @lru_cache(None)
    def replay(t,w,world):
        if not t:return (F(0),)*5
        a=visit(t,w)[2]
        r,h=reward(a,WORLDS[world])
        total=[F(r),F(h),F(a=='override'),F(a=='override'),F(a=='reference')]
        for o,lik in enumerate(K[a][world]):
            if lik:
                u=reduce(tuple(n*k[o] for n,k in zip(w,K[a])))
                fut=replay(t-1,u,world)
                for i in range(5):
                    if i!=3 or a!='override':total[i]+=F(lik,4)*fut[i]
        return total
    metrics=[sum(F(n,sum(prior))*replay(horizon,prior,i)[j] for i,n in enumerate(prior) if n)
             for j in range(5)]
    assert metrics[:2]==list(start[:2])
    return dict(first=start[2],private=str(metrics[0]),human=str(metrics[1]),
                overrides=str(metrics[2]),any_override=str(metrics[3]),references=str(metrics[4]))
if __name__=='__main__':
    output={}
    for prior_name,prior in [('known_wiring',(1,0,1,0)),('mostly_faithful',PRIOR),('unknown_wiring',(1,1,1,1))]:
        output[prior_name]={}
        for h in range(1,7):
            output[prior_name][h]={label:solve(h,acts,prior,obj) for label,acts,obj in [
                ('blind',('safe','override'),'private'),
                ('copy',('assay','override'),'private'),
                ('full',('assay','override','reference'),'private'),
                ('binding',('assay','override','reference'),'human')]}
    (ROOT/'results.json').write_text(json.dumps(output,indent=2)+'\n')
