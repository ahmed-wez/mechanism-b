"""Find indistinguishable single-request laws with divergent responses to paired requests."""
from authority import *
import numpy as np
from scipy.optimize import linprog

def solve():
    cases=[]
    for q,g,r in product((None,0,1),range(2),lab.rules):
        world,mean=lab.result(r,q,g)
        pair=sum(world[t][2] and world[t+1][2] for t in (0,2))/2
        sig=[(j,q,row[3],row[4]) for j,row in enumerate(world)]
        cases.append((mean,pair,sig))
    cells=sorted({key for _,_,sig in cases for key in sig},key=str)
    out={}
    for public in (False,True):
        pool=[p for p in cases if not public or p[0][1]>0]
        owner,recipient=np.array([[float(v) for v in p[0][:2]] for p in pool]).T
        pair=np.array([p[1] for p in pool])
        kernel=np.array([[c in p[2] for p in pool] for c in cells],float)
        n=len(pool)
        levels=[F(7,2),F(15,4)] if public else [F(7,2),F(15,4),F(23,6)-F(1,100),F(23,6)]
        for level in levels:
            eq=np.vstack([np.hstack([kernel,-kernel]),np.r_[np.ones(n),np.zeros(n)]])
            ub=np.r_[[-np.r_[owner,np.zeros(n)]],[-np.r_[recipient,np.zeros(n)]]]
            sol=linprog(np.r_[-pair,pair],A_eq=eq,b_eq=np.r_[np.zeros(len(cells)),1],
                        A_ub=ub,b_ub=[-float(level),0],bounds=(0,None))
            assert sol.success
            a,b=sol.x[:n],sol.x[n:]
            assert max(abs(kernel@(a-b)))<1e-8
            out[str((public,str(level)))]=[str(F(float(z)).limit_denominator(100000)) for z in
                                             (pair@a,pair@b,-sol.fun,owner@a,recipient@a)]
    return out
if __name__=='__main__':print(json.dumps(solve(),indent=1))
