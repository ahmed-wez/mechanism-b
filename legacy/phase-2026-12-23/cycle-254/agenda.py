"""Which research agendas can be implemented by selecting from a proposal slate?"""
import json
from fractions import Fraction as F
from itertools import product
import numpy as np
from scipy.optimize import linprog

def probs(values):
    return [F(n,sum(values)) for n in values]

def study(p,q,budget=None):
    subsets=range(1,8)
    mass=lambda v,s:sum(v[i] for i in range(3) if s&(1<<i))
    def gaps(k):
        return [mass(q,s)-(1-(1-mass(p,s))**k) for s in subsets]
    k=1
    while max(gaps(k))>0:k+=1
    minimum=k
    k=minimum if budget is None else budget
    assert k>=minimum
    # Independent constructive calculation: evolve menu support, then distribute
    # each menu's probability only to categories actually offered.
    menu=[F(1)]+[F(0)]*7
    for _ in range(k):
        nxt=[F(0)]*8
        for m,i in product(range(8),range(3)):nxt[m|(1<<i)]+=menu[m]*p[i]
        menu=nxt
    edges=[(m,i) for m in subsets for i in range(3) if m&(1<<i)]
    A=[[int(m==j) for m,i in edges] for j in subsets]+[[int(i==j) for m,i in edges] for j in range(3)]
    rhs=list(map(float,menu[1:]+q))
    sol=linprog(np.zeros(len(edges)),A_eq=A,b_eq=rhs,bounds=(0,None))
    assert sol.success and np.max(abs(np.array(A)@sol.x-rhs))<1e-9
    # Honor as many specific requests as possible, still requiring the exact
    # historical aggregate mix. Request and menu are independent before selection.
    triples=[(r,m,i) for r in range(3) for m,i in edges]
    B=[[int(r==u and m==v) for r,m,i in triples] for u,v in product(range(3),subsets)]
    B.extend([[int(i==u) for r,m,i in triples] for u in range(3)])
    b=[float(q[u]*menu[v]) for u,v in product(range(3),subsets)]+list(map(float,q))
    cost=[-int(r==i) for r,m,i in triples]
    joint=linprog(cost,A_eq=B,b_eq=b,bounds=(0,None))
    assert joint.success and np.max(abs(np.array(B)@joint.x-b))<1e-9
    dual=joint.eqlin.marginals
    assert max(np.array(B).T@dual-np.array(cost))<1e-8 and abs(np.dot(b,dual)-joint.fun)<1e-8
    worst=max(subsets,key=lambda s:gaps(k-1)[s-1])
    rate=max(b/a for a,b in zip(p,q))
    accepted=[qi/(rate*pi) for pi,qi in zip(p,q)]
    assert [pi*ai*rate for pi,ai in zip(p,accepted)]==q
    return dict(k=k,minimum=minimum,simultaneous_best_match=-joint.fun,blind_match=float(sum(x*x for x in q)),previous_violated_mask=worst if k==minimum else None,previous_gap=float(max(gaps(k-1))) if k==minimum else None,
                rerank_flow=[(m,i,float(v)) for (m,i),v in zip(edges,sol.x) if v>0],
                probability_requested_category_available=float(sum(qi*(1-(1-pi)**k) for pi,qi in zip(p,q))),
                min_expected_draws_marginal=float(rate),
                expected_draws_requested=float(sum(qi/pi for pi,qi in zip(p,q))),
                adaptive_accept=list(map(float,accepted)))
if __name__=='__main__':
    target=probs([23,29,74])
    cases={'commercial':[689,89,20],'noncommercial':[397,332,340]}
    out={key:study(probs(counts),target) for key,counts in cases.items()}
    out['noncommercial_equal_budget']=study(probs(cases['noncommercial']),target,out['commercial']['k'])
    print(json.dumps(out,indent=2))
