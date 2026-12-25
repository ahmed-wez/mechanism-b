"""Causal compression of a learned scientific state under later interventions."""
from itertools import product
from functools import lru_cache
from pathlib import Path
import sys,json
import numpy as np
from scipy.optimize import linprog
here=Path(__file__).resolve().parent
sys.path.insert(0,str(here.parent/'cycle-397'))
from organism import sample
spec=json.loads((here.parent/'cycle-397/results.json').read_text())['child']
groups=[spec['science'][s] for s in spec['encode']]
rows=[spec['decisions'][s] for s in spec['encode']]
active=[x for x,c in enumerate(groups) if c==0]
types=sorted(set(tuple(rows[x][:3]) for x in active))
assert all(row[3]==0 for row in rows)
assert all(not any(rows[x]) for x,c in enumerate(groups) if c!=0)
late=sample({'1999'})
weights=np.array([[sum(late[x,j] for x in active if tuple(rows[x][:3])==r)
                   for j in range(3)] for r in types])
def partitions(n):
    def rec(v):
        if len(v)==n:yield v;return
        for i in range(max(v)+2):yield from rec(v+(i,))
    yield from rec((0,))
def policies(k):
    # Pure encoder, followed by arbitrary Boolean decoder for each reachable query.
    for p in partitions(len(types)):
        n=max(p)+1
        if n>k:continue
        for actions in product(range(8),repeat=n):
            a=np.array([[(actions[c]>>j)&1 for j in range(3)] for c in p])
            yield np.abs(a-types)
def game(matrix):
    # Pure losses by policy and challenge. Solve the challenger's smaller LP.
    m=np.unique(matrix,axis=0);s=m.shape[1]
    a=np.column_stack((-m,np.ones(len(m))))
    fit=linprog([0]*s+[-1],A_ub=a,b_ub=np.zeros(len(m)),
                A_eq=[[1]*s+[0]],b_eq=[1],bounds=(0,None))
    assert fit.success
    mix=-fit.ineqlin.marginals
    assert np.isclose(sum(mix),1)
    assert np.isclose(max(mix@m),min(m@fit.x[:-1]))
    return dict(value=float(-fit.fun),dual=fit.x[:-1].tolist(),
                support=int(sum(mix>1e-9)),certificate=[
                    [float(v),row.tolist()] for row,v in zip(m,mix) if v>1e-9])
def run(k):
    mats=np.array(list(policies(k)));flat=mats.reshape((len(mats),-1))
    return dict(programs=len(mats),fixed_world=game(flat),
                public_tape_late_question=game(mats.max(axis=2)),
                best_empirical=int(np.min(flat@weights.ravel())),
                preannounced=[int(mats[:,:,j].max(axis=1).min()) for j in range(3)])
if __name__=='__main__':
    print(json.dumps({k:run(k) for k in range(1,5)},indent=1))
