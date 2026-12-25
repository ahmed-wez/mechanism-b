"""Infer later choices from anonymous, finite-population condition counts."""
from fractions import Fraction as F
from functools import lru_cache
from itertools import permutations, product
from pathlib import Path
import json

X=(4,6,8,10)
WORLDS=[tuple(zip(X,ys)) for ys in permutations((0,2,4,6))
        if all(y<=x for x,y in zip(X,ys))]
TESTS=tuple(product((F(1,3),F(2,3)),(F(7,2),F(9,2),F(11,2),F(13,2))))

def accept(world,q,w):
    return sum((1-q)*x+q*y<=w for x,y in world)

def financing(count):
    # Four separate opportunities. Each acceptance supplies one agreed move;
    # each rejection creates one follow-up record regardless of on-time service.
    return 4-count

def learn(probes,full=False):
    reads=[tuple(accept(w,*probe) for w in WORLDS) for probe in probes]
    labels=[i if full else tuple(financing(accept(w,*t)) for t in TESTS)
            for i,w in enumerate(WORLDS)]
    @lru_cache(None)
    def solve(ids):
        if len({labels[i] for i in ids})==1:
            return 0,{'output':labels[ids[0]],'remaining':len(ids)}
        best=(100,None)
        for j,values in enumerate(reads):
            groups={}
            for i in ids:groups.setdefault(values[i],[]).append(i)
            if len(groups)==1:continue
            children={key:solve(tuple(g)) for key,g in groups.items()}
            depth=1+max(d for d,_ in children.values())
            if depth<best[0]:
                best=depth,{'probe':[str(v) for v in probes[j]],'next':
                            {k:t for k,(_,t) in children.items()}}
        return best
    depth,tree=solve(tuple(range(len(WORLDS))))
    return (depth if tree else None),tree

if __name__=='__main__':
    wages=[F(i,2) for i in range(21)]
    menus={'endpoints':(F(0),F(1)),'half':(F(1,2),),'quarter':(F(1,4),),
           'combined':(F(1,4),F(1,2),F(3,4))}
    result={}
    root=Path(__file__).resolve().parent
    for name,risks in menus.items():
        probes=tuple(product(risks,wages))
        depth,tree=learn(probes)
        full,_=learn(probes,True)
        result[name]=dict(policy_depth=depth,full_depth=full)
        if name=='combined':
            file=root/'method.json'
            file.write_text(json.dumps(tree,indent=2)+'\n')
            policy=json.loads(file.read_text())
            trials=probes_used=0
            wages_paid=exposures=reserve=F(0)
            for w in WORLDS:
                node=policy
                while 'probe' in node:
                    risk,wage=map(F,node['probe'])
                    observation=accept(w,risk,wage)
                    wages_paid+=observation*wage
                    exposures+=risk*(len(w)-observation)
                    reserve=max(reserve,len(w)*wage)
                    node=node['next'][str(observation)]
                    probes_used+=1
                expected=[financing(accept(w,*t)) for t in TESTS]
                assert expected==node['output']
                trials+=len(TESTS)
            result['transfer']=dict(worlds=len(WORLDS),decisions=trials,
                                    probes_over_worlds=probes_used,wages_over_worlds=str(wages_paid),
                                    expected_misses_over_worlds=str(exposures),
                                    peak_full_wage_escrow=str(reserve),errors=0)
    print(json.dumps(result,indent=2))
