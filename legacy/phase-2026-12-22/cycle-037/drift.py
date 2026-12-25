"""Exact worst-case adaptive probe length under a job-local display change."""
from functools import lru_cache
from itertools import product
from pathlib import Path
import json,runpy

root=Path(__file__).resolve().parent
env=runpy.run_path(str(root/'reference.py'))
ps=env['labels']

def shortest(routes,limit):
    # For each (target,last map), retain minimum switches used by any history.
    rows=[env['lab'][r] for r in sorted(routes)]
    start=(0,)*(6*len(rows))
    dead=limit+1
    @lru_cache(None)
    def children(state,k):
        frontier=[[] for _ in range(3)]
        for ri,row in enumerate(rows):
            old=state[ri*6:(ri+1)*6]
            change=min(old)+1
            for j,p in enumerate(ps):
                used=min(dead,old[j],change)
                for bit in range(3):
                    frontier[bit].append(used if p[row[k]]==bit else dead)
        return tuple(tuple(v) for v in frontier if min(v)<dead)
    @lru_cache(None)
    def wins(state,depth):
        if sum(min(state[i:i+6])<dead for i in range(0,len(state),6))<=1:return True
        if depth==0:return False
        return any(all(wins(s,depth-1) for s in children(state,k)) for k in range(4))
    for depth in range(1,3*(2*limit+1)+1):
        if wins(start,depth):return depth
    raise AssertionError("repeated block bound failed")

if __name__=='__main__':
    out={key:{str(j):shortest(routes,j) for j in (0,1)}
         for key,routes in env['groups'].items() if len(routes)>1}
    (root/'drift.json').write_text(json.dumps(out,indent=2)+'\n')
    print(out)
