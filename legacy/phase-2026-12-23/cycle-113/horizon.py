"""Compare sharing one discovery with later opportunities to conduct fresh informative experiments."""
from functools import lru_cache
from fractions import Fraction as F
import json
from plasticity import MODES,PRIOR,A,operate,choose

def test():
    @lru_cache(None)
    def scores(modes,n):
        if not n:return {k:F(0) for k in A}
        mass=sum(PRIOR[i] for i in modes);grid={}
        for k in A:
            blocks={}
            for i in modes:
                r=operate(MODES[i],k,2)[0]
                blocks.setdefault(r,[]).append(i)
            grid[k]=sum(F(sum(PRIOR[i] for i in group),mass)*
                (r+max(scores(tuple(group),n-1).values())) for r,group in blocks.items())
        return grid
    rows=[];modes=tuple(range(3))
    for jobs in (2,3,5,12):
        full=scores(modes,jobs)
        shared={k:scores(modes,1)[k]+(jobs-1)*(scores(modes,2)[k]-scores(modes,1)[k]) for k in A}
        rows.append(dict(jobs=jobs,adaptive_first=choose(full),shared_first=choose(shared),
              adaptive_advantage_of_two=full[2]-full[1],shared_advantage_of_two=shared[2]-shared[1]))
    return rows
if __name__=='__main__':print(json.dumps(test(),default=str,indent=2))
