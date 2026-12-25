"""Upper benchmark allowing partial experiments, lotteries, and costless skipping."""
from fractions import Fraction as F
from scipy.optimize import linprog
from offers import roles, n, entry
import json


def bound(q,g):
    rows=[]; bounds=[]
    # For each report: participate probability, move probability, award probability, pay.
    def vec(i,vals):
        row=[F(0)]*(4*n)
        row[4*i:4*i+4]=vals
        return row
    def add(row,b):
        rows.append(row);bounds.append(b)
    for i,(r,L) in enumerate(roles):
        aq=4*q*(r=='C')
        util=(-aq-entry,aq-4,L,1)
        ui=vec(i,util)
        add([-v for v in ui],-F(L,2))
        for j in range(n):
            add([a-b for a,b in zip(vec(j,util),ui)],0)
        for coeff,b in [((1,0,0,0),1),((-1,1,0,0),0),
                        ((-F(1,2),0,1,0),F(1,2)),
                        ((-F(1,2),0,-1,0),-F(1,2)),((0,0,0,1),8)]:
            add(vec(i,coeff),b)
    c=[v for role,_ in roles for v in (0,0,-g if role=='C' else g,1)]
    lp=linprog(c,A_ub=rows,b_ub=bounds,bounds=(0,None))
    assert lp.success
    rat=lambda t:F(float(t)).limit_denominator(100000)
    x=list(map(rat,lp.x)); y=list(map(rat,lp.ineqlin.marginals))
    dot=lambda a,b:sum(i*j for i,j in zip(a,b))
    assert min(x)>=0 and max(y)<=0 and all(dot(a,x)<=b for a,b in zip(rows,bounds))
    assert all(sum(row[i]*m for row,m in zip(rows,y))<=c[i] for i in range(len(c)))
    assert dot(c,x)==dot(y,bounds)
    return dict(upper_margin=str(-dot(c,x)/n),
                expected_misses=str(q*sum(x[4*i]-x[4*i+1] for i in range(n))/n))

if __name__=='__main__':
    print(json.dumps({str(q):bound(q,8) for q in (F(1,8),F(1,2),F(1))},indent=2))
