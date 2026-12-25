"""Forward propagation using actual hidden types. No posterior value used for scoring."""
from collections import defaultdict
from fractions import Fraction as F
from itertools import product
import json
from succession import W,planner,R,D
from recovery import read
def run(safe):
    rules={};n=8;value=planner(True,False,safe=safe,policy=rules)(n,W)
    population={(w,W):F(1,8) for w in W};counts=defaultdict(F)
    for h in range(n,0,-1):
        after=defaultdict(F)
        for (w,belief),mass in population.items():
            for phase,y in product(range(4),(0,1)):
                m=mass/8;hidden=tuple(product(belief,(0,1)));used=0
                while True:
                    motion,v=rules[h,phase,hidden,used]
                    if motion=='trial':break
                    observed=read(v,*w,phase,y);counts['reads']+=m;used|=1<<v
                    hidden=tuple((u,z) for u,z in hidden if read(v,*u,phase,z)==observed)
                if v:
                    counts['loaded trials' if y else 'empty trials']+=m
                    hidden=tuple((u,z) for u,z in hidden if z==y)
                elif y:counts['missed loads']+=m
                carried=tuple(sorted({u for u,z in hidden}))
                assert w in carried
                after[w,carried]+=m
        population=after
    assert sum(population.values())==1
    net=counts['loaded trials']-D*(counts['loaded trials']+counts['empty trials'])-R*counts['reads']
    assert net==value
    counts['net']=net
    counts['terminal identity known']=sum(m for (w,belief),m in population.items() if len({k[0] for k in belief})==1)
    return {k:str(v) for k,v in counts.items()}
if __name__=='__main__':print(json.dumps({str(b):run(b) for b in (False,True)},indent=2))
