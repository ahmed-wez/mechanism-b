"""Distributed one-way synthesis with independent local jobs and public randomization."""
from pathlib import Path
from itertools import product
from fractions import Fraction as F
from math import lcm
import numpy as np,json
from scipy.optimize import linprog
D=Path(__file__).resolve().parent
def solve(reliabilities,goal):
    # A seed fixes the message truth table. Conditioned on it, only local answer marginals matter.
    def ix(arm,rule,port):return (arm*16+rule)*13+port
    N=2*16*13+1;eq=[];rhs=[];ub=[];limits=[]
    for a in range(2):
        row=np.zeros(N)
        for rule in range(16):
            mass=ix(a,rule,0);row[mass]=1
            for port in range(1,13):
                limit=np.zeros(N);limit[ix(a,rule,port)]=1;limit[mass]=-1
                ub.append(limit);limits.append(0)
        eq.append(row);rhs.append(1)
    for r in reliabilities:
        keep=(1+r)/2
        for left,right,kind in product(range(4),range(4),range(2)):
            row=np.zeros(N);v=[(u>>1)^((u&1) if kind==0 else 0) for u in (left,right)]
            for a,rule in product(range(2),range(16)):
                sign=2*a-1;m=(rule>>left)&1
                row[ix(a,rule,1+left)]+=sign*(2*v[0]-1)
                for delivered in range(2):
                    row[ix(a,rule,5+2*right+delivered)]+=sign*(2*v[1]-1)*float(keep if m==delivered else 1-keep)
            if kind==goal:eq.append(row);rhs.append(0)
            else:
                row=-row;row[-1]=(left^right)&1
                ub.append(row);limits.append(0)
    A=np.array(eq+ub);b=np.array(rhs+limits);objective=np.r_[np.zeros(N-1),-1]
    res=linprog(objective,A_ub=ub,b_ub=limits,A_eq=eq,b_eq=rhs,bounds=(0,None));assert res.success
    # Input reliabilities are dyadic. Verify both optimality bounds with integers.
    A32=np.rint(32*A).astype(np.int64);assert np.allclose(A32,32*A)
    def integers(values):
        rat=[F(float(x)).limit_denominator(10000) for x in values];sc=lcm(*(v.denominator for v in rat))
        assert sc<10**8
        return np.array([int(v*sc) for v in rat]),sc
    x,sc=integers(res.x);y,sy=integers(np.r_[res.eqlin.marginals,res.ineqlin.marginals])
    lhs=A32@x-32*b*sc
    assert not np.any(lhs[:len(eq)]) and lhs[len(eq):].max()<=0 and x.min()>=0
    assert y[len(eq):].max()<=0 and np.all(y@A32<=32*sy*objective)
    value=F(int(x[-1]),sc);assert value==F(-int(y@b),sy)
    return dict(r=[str(v) for v in reliabilities],goal=goal,optimal=str(value))
def main():
    rows=[solve(rs,g) for rs in [(F(0),),(F(1,2),),(F(3,4),),(F(1),),(F(1,2),F(3,4))] for g in (0,1)]
    (D/'bounds.json').write_text(json.dumps(rows,indent=2)+'\n');print(rows)
if __name__=='__main__':main()
