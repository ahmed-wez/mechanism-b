"""Find the attainable protection frontier with a private subscriber and a public research ledger."""
from representation import technology,H,cost,values,F,mean
from functools import lru_cache
import json
import numpy as np
from scipy.optimize import linprog
from sympy import Matrix

def hull():
    def point(x):
        val,q,_=technology(x,H,cost)
        return q,x*q-val
    def between(a,b):
        slope=(b[1]-a[1])/(b[0]-a[0]);c=point(slope)
        if slope*c[0]-c[1]<=slope*a[0]-a[1]:return [a,b]
        return between(a,c)[:-1]+between(c,b)
    return between(point(F(-1)),point(F(2)))

def solve(m):
    pts=hull();n=len(values);length=len(pts)
    base=[technology(v,H,cost) for v in values]
    # Each positive increment in q costs the slope of the corresponding frontier segment.
    # Segment bounds and increasing slopes suffice: cheaper units can always replace dearer ones.
    slopes=[(k1-k0)/(q1-q0) for (q0,k0),(q1,k1) in zip(pts,pts[1:])]
    width=[b[0]-a[0] for a,b in zip(pts,pts[1:])]
    l=len(slopes);size=n*(l+1)
    def blank():return [F(0)]*size
    def start(i):return i*(l+1)
    rows=[];rhs=[];bounds=[];objective=blank()
    for i,v in enumerate(values):
        a=start(i);u=a+l
        bounds.extend([(F(0),w) for w in width]+[(base[i][0],F(2))])
        row=blank();row[u]=1
        for t,s in enumerate(slopes):
            row[a+t]=s-v+m
            objective[a+t]=(s-v+m)/n
        rows.append(row);rhs.append(m*base[i][1])
        for j,w in enumerate(values):
            if i==j:continue
            row=blank();row[u]=-1;row[start(j)+l]=1
            for t in range(l):row[start(j)+t]=v-w
            rows.append(row);rhs.append(0)
    result=linprog(np.asarray(objective,float),A_ub=np.asarray(rows,float),b_ub=np.asarray(rhs,float),
                   bounds=[(float(a),float(b)) for a,b in bounds],method='highs')
    assert result.success
    # Reconstruct a primal vertex on the unfixed columns.
    x=[None]*size
    for i,(a,b) in enumerate(bounds):
        if abs(result.x[i]-float(a))<1e-9:x[i]=a
        elif abs(result.x[i]-float(b))<1e-9:x[i]=b
    free=[i for i,z in enumerate(x) if z is None]
    tight=[r for r,z in enumerate(result.ineqlin.residual) if abs(z)<1e-9]
    if free:
        A=Matrix([[rows[r][i] for i in free] for r in tight])
        b=Matrix([rhs[r]-sum(z*t for z,t in zip(rows[r],x) if t is not None) for r in tight])
        solved,params=A.gauss_jordan_solve(b)
        for i,z in zip(free,solved):x[i]=F(z.subs({p:0 for p in params}))
    assert all(a<=z<=b for z,(a,b) in zip(x,bounds))
    assert all(sum(v*w for v,w in zip(row,x))<=b for row,b in zip(rows,rhs))
    welfare=-sum(v*w for v,w in zip(objective,x))
    # Upper bound using nonnegative approximate duals and exact maximization over the box.
    y=[F(max(0,round(-z*10**9)),10**9) for z in result.ineqlin.marginals]
    upper=sum(a*b for a,b in zip(y,rhs))
    for i,(lo,hi) in enumerate(bounds):
        coef=-objective[i]-sum(w*r[i] for w,r in zip(y,rows))
        upper+=coef*(hi if coef>0 else lo)
    assert 0<=upper-welfare<F(1,10**6)
    return dict(vertices=length,welfare=str(welfare),certified_upper=str(upper),
                quantities=[str(sum(x[start(i):start(i)+l])) for i in range(n)],
                buyer_utilities=[str(x[start(i)+l]) for i in range(n)])
if __name__=='__main__':print(json.dumps(solve(F(1,4)),indent=2))
