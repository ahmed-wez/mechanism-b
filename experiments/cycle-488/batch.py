"""Joint fixed-memory handoffs. No observation of the future request at encoding."""
from fractions import Fraction as F
from itertools import combinations, product
import json
from pathlib import Path
import sys
import numpy as np

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'cycle-181'))
from selection import worlds

hist,mass,h,y=worlds(2)
freq=mass.sum(axis=1)
one=np.stack([7*mass[:,a]+freq*(y==b) for a,b in product(range(2),repeat=2)],axis=1)
den=8*64**2
pairs=list(product(range(4),repeat=2))
table=np.column_stack([(one[:,a,None]*freq[None,:]+freq[:,None]*one[None,:,b]).ravel()
                       for a,b in pairs])
def solve():
    scores={c:int(table[:,c].max(axis=1).sum()) for c in combinations(range(16),4)}
    best=max(scores,key=scores.get)
    chosen=table[:,best].argmax(axis=1)
    pop=[int(sum((freq[:,None]*freq[None,:]).ravel()[chosen==i])) for i in range(4)]
    out=dict(best=best,profiles=[pairs[k] for k in best],enc=chosen.tolist(),mass=pop,
             score=str(F(scores[best],2*8*64**4)),optimal_codebooks=sum(s==scores[best] for s in scores.values()),
             baseline=str(F(773,1024)),optima_single=[])
    for n in (1,2,3,4):
        opts=max(sum(one[:,c].max(axis=1)) for c in combinations(range(4),n))
        out['optima_single'].append(str(F(int(opts),den)))
    return out
if __name__=='__main__':
    out=solve()
    (HERE/'two.json').write_text(json.dumps(out,indent=2))
    print({k:v for k,v in out.items() if k!='enc'})
