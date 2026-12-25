"""Exact separation oracle for joint planning with three adaptive reads."""
from inquiry import bits,ids,weights,total,base,leaf_table,trees,parts
from fractions import Fraction as Q
from functools import lru_cache
import numpy as np,json

def solve(row):
    u=np.column_stack((np.zeros(len(ids),dtype=int),bits[:,::2]))
    v=u-np.column_stack((np.zeros(len(ids),dtype=int),bits[:,row['pair']]))
    @lru_cache(None)
    def scores(group):
        ix=list(group)
        return list(zip(map(int,weights[ix]@u[ix]),map(int,weights[ix]@v[ix])))
    def oracle(w):
        @lru_cache(None)
        def branch(group,left):
            cand=scores(group).copy()
            if left:
                for i in range(8):
                    low=tuple(j for j in group if not bits[j,i]); high=tuple(j for j in group if bits[j,i])
                    if low and high:
                        a,b=branch(low,left-1),branch(high,left-1)
                        cand.append((a[0]+b[0],a[1]+b[1]))
            return max(cand,key=lambda a:((w.denominator-w.numerator)*a[0]+w.numerator*a[1],a))
        return branch(tuple(range(len(ids))),3)
    # Recover integral baseline scores from three-read public comparator.
    U,V=[round(x*total) for x in row['baseline']]
    def residual(w):
        x,y=oracle(w)
        return (1-w)*(x-U)+w*(y-V),x-U,y-V
    vertices={residual(Q(i))[1:] for i in (0,1)}
    while True:
        points={Q(0),Q(1)}
        for a,b in vertices:
            for c,d in vertices:
                den=a-b-c+d
                if den and 0<Q(a-c,den)<1:points.add(Q(a-c,den))
        score,w=min((max((1-t)*x+t*y for x,y in vertices),t) for t in points)
        actual,x,y=residual(w)
        if actual==score:break
        assert actual>score and (x,y) not in vertices
        vertices.add((x,y))
    return dict(pair=row['pair'],support_weight=str(w),best_joint_minimum_gain=str(score/total),
        gain=float(score/total),vertices=[list(a) for a in sorted(vertices)])
if __name__=='__main__':
    print(json.dumps([solve(r) for r in json.loads((base/'results.json').read_text())],indent=1))
