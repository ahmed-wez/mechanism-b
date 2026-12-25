"""Optimize service among fair independent unknown types at the public price boundary."""
from fractions import Fraction as F
from itertools import product
from math import comb
from scipy.optimize import linprog
import json
from reports import HIGH,LOW
def max_service(n):
    # x[k,j] is joint probability of k true highs and j actual upgrades, all high.
    cells=[(k,j) for k in range(n+1) for j in range(k+1)]
    marg=[F(comb(n,k),2**n) for k in range(n+1)]
    A=[[int(k==i) for k,j in cells] for i in range(n+1)]
    A += [[(2*k-n)*int(j==i) for k,j in cells] for i in range(n+1)]
    b=marg+[F(0)]*(n+1);c=[-j for k,j in cells]
    res=linprog(c,A_eq=A,b_eq=b,bounds=(0,None),method='highs');assert res.success
    rat=lambda z:F(float(z)).limit_denominator(10**8)
    x=list(map(rat,res.x));y=list(map(rat,res.eqlin.marginals))
    assert min(x)>=0 and all(sum(a*z for a,z in zip(row,x))==v for row,v in zip(A,b))
    assert all(sum(row[i]*yy for row,yy in zip(A,y))<=c[i] for i in range(len(cells)))
    val=-sum(ci*z for ci,z in zip(c,x))
    assert val==-sum(yy*v for yy,v in zip(y,b))
    return dict(n=n,mean=str(val),assignments=[[k,j,str(z/marg[k])] for (k,j),z in zip(cells,x) if z],
                dual=list(map(str,y)))
def pairing():
    pay=F(1,4); rows={}
    for typ,v in enumerate((LOW,HIGH)):
        for report in (0,1):
            utility=F(0)
            for partner in (0,1):
                if report!=partner:
                    utility+=(v-pay if report else pay)/2
            rows[f'{typ}/{report}']=str(utility)
    return rows
if __name__=='__main__':print(json.dumps(dict(pair_utilities=pairing(),optima=[max_service(n) for n in range(0,11,2)]),indent=2))
