"""Optimize funded direct menus; verify each reported optimum in rational arithmetic."""
from fractions import Fraction as F
from itertools import product
from pathlib import Path
import json
from scipy.optimize import linprog

roles=tuple(product(('C','S'),(4,8,12)))
n=len(roles)
epsilon=F(1,4)
entry=F(1,4)

def solve(q,cap,gain,pooled,strict=False):
    A=[]; b=[]
    def row(entries,bound):
        values=[F(0)]*(2*n)
        for col,val in entries: values[col]+=val
        A.append(values); b.append(F(bound))
    def gross(role,action):
        return -4 if action=='C' else -4*q*(role=='C')
    for i,(r,L) in enumerate(roles):
        row([(i,-L),(n+i,-1)],gross(r,r)-F(L,2)-entry)
        for j,(s,_) in enumerate(roles):
            if i==j:continue
            row([(j,L),(n+j,1),(i,-L),(n+i,-1)],
                gross(r,r)-gross(r,s)-(epsilon if r!=s else (F(1,16) if strict else 0)))
            if pooled and r==s:
                row([(i,1),(j,-1)],0)
                row([(n+i,1),(n+j,-1)],0)
        for col,upper in ((i,1),(n+i,cap)):
            row([(col,1)],upper)
            row([(col,-1)],0)
    # Minimize the negative of total founder margin. All bounds are explicit.
    c=[-gain if role=='C' else gain for role,_ in roles]+[1]*n
    lp=linprog(c,A_ub=A,b_ub=b,bounds=(None,None))
    if not lp.success:
        assert lp.status==2
        return None
    rational=lambda v:F(float(v)).limit_denominator(100000)
    x=list(map(rational,lp.x)); dual=list(map(rational,lp.ineqlin.marginals))
    dot=lambda u,v:sum(i*j for i,j in zip(u,v))
    assert all(dot(r,x)<=limit for r,limit in zip(A,b))
    assert all(y<=0 for y in dual)
    assert all(sum(y*r[k] for y,r in zip(dual,A))==val for k,val in enumerate(c))
    assert dot(c,x)==dot(dual,b)
    return dict(margin=str(-dot(c,x)/n),grant_gap=str((sum(x[:3])-sum(x[3:6]))/3),
                mean_pay=str(sum(x[n:])/n),max_pay=str(max(x[n:])),
                offers=[dict(role=r,rent=L,assignment=str(x[i]),pay=str(x[n+i])) for i,(r,L) in enumerate(roles)])

if __name__=='__main__':
    results={}
    for q,gain in ((F(1,8),8),(F(1,2),8),(F(1),8),(F(1),16)):
        for tag,pooled,strict in [('common',True,False),('menu',False,False),('strict',False,True)]:
            results[f'risk={q} gain={gain} {tag}']=solve(q,8,gain,pooled,strict)
    print(json.dumps(results,indent=2))
