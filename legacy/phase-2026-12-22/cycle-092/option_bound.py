"""Named allocations with a price constraint and one or more observable continuation values."""
import json
from fractions import Fraction as F
from math import comb
from scipy.optimize import linprog
def optimum(n,strikes):
    cells=[(k,j) for k in range(n+1) for j in range(k+1)]
    prior=[F(comb(n,k),2**n) for k in range(n+1)]
    moments=[list(range(n+1))]+[[max(0,k-s) for k in range(n+1)] for s in strikes]
    rows=[[int(k==z) for k,j in cells] for z in range(n+1)]
    rhs=list(prior)
    for v in moments:
        mean=sum(p*x for p,x in zip(prior,v))
        for z in range(n+1):
            rows.append([(v[k]-mean)*int(j==z) for k,j in cells]);rhs.append(0)
    cost=[-j for k,j in cells]
    result=linprog(cost,A_eq=rows,b_eq=rhs,bounds=(0,None),method='highs')
    assert result.success
    exact=lambda z:F(float(z)).limit_denominator(100000)
    x=list(map(exact,result.x));y=list(map(exact,result.eqlin.marginals))
    # Recover a basic feasible solution exactly when denominators on its support are large.
    from sympy import Matrix
    support=[i for i,z in enumerate(result.x) if z>1e-10]
    basis=Matrix([[row[i] for i in support] for row in rows])
    values=basis.gauss_jordan_solve(Matrix(rhs))[0]
    x=[F(0)]*len(cells)
    for i,z in zip(support,values): x[i]=F(z)
    assert min(x)>=0 and all(sum(a*b for a,b in zip(row,x))==v for row,v in zip(rows,rhs))
    assert all(sum(row[i]*yy for row,yy in zip(rows,y))<=c for i,c in enumerate(cost))
    primal=-sum(c*z for c,z in zip(cost,x))
    assert primal==-sum(yy*v for yy,v in zip(y,rhs))
    return str(primal)
if __name__=='__main__':
    print(json.dumps({n:{key:optimum(n,s) for key,s in [('price',[]),('wait',[n//2]),('one_unit_strike',[1])]}
                      for n in (2,4,6,8,10)},indent=2))
