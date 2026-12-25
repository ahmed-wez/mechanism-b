"""Search all randomized, preauthorized recommendation procedures on the physical trees."""
import json
from pathlib import Path
import numpy as np
from scipy.optimize import linprog
from scipy.sparse import coo_matrix
from frontier import trees,TABLES,exact_physical_weights

def optimize(row, margin=0):
    p=exact_physical_weights();p=p/p.sum()
    u=np.column_stack((np.zeros(256),TABLES[:,::2]))
    v=u-np.column_stack((np.zeros(256),TABLES[:,row['pair']]))
    n=len(trees); width=n*21+1
    eq=[];ineq=[];target=[]
    def matrix(entries,count):
        a,b,c=zip(*entries)
        return coo_matrix((c,(a,b)),shape=(count,width)).tocsr()
    comparison=[(a,b) for a in range(5) for b in range(5) if a!=b]
    for k,(i,j,l) in enumerate(trees):
        eq.append((4*n,k,1)); bit=TABLES[:,i]
        leaf=2*bit+np.where(bit,TABLES[:,l],TABLES[:,j])
        for s in range(4):
            m=leaf==s
            ex=p[m]@u[m]; ev=p[m]@v[m]
            eq.append((4*k+s,k,-1))
            for a in range(5):
                col=n+20*k+5*s+a
                eq.append((4*k+s,col,1))
                ineq.extend([(0,col,-ex[a]),(1,col,-ev[a])])
                for t,(rec,alt) in enumerate(comparison):
                    if rec==a:ineq.append((t+2,col,ev[alt]-ev[a]+margin*p[m].sum()))
    eqmat=matrix(eq,4*n+1); eqrhs=np.r_[np.zeros(4*n),1]
    ineq.extend([(0,width-1,1),(1,width-1,1)])
    mat=matrix(ineq,22)
    old=json.loads((Path(__file__).resolve().parents[1]/'cycle-372/oracle.json').read_text())['rows']
    u0,h0,_=next(r for r in old if r['pair']==row['pair'])['policies']['founder/none']['physical']
    rhs=np.r_[-u0/2,-(u0-h0)/2,np.zeros(20)]
    c=np.zeros(width);c[-1]=-1
    sol=linprog(c,A_eq=eqmat,b_eq=eqrhs,A_ub=mat,b_ub=rhs,bounds=(0,None),method='highs')
    assert sol.success and np.max(mat@sol.x-rhs)<1e-8 and np.max(abs(eqmat@sol.x-eqrhs))<1e-8
    dual=sol.eqlin.marginals@eqrhs+sol.ineqlin.marginals@rhs
    assert abs(dual-sol.fun)<1e-8 and min(c-eqmat.T@sol.eqlin.marginals-mat.T@sol.ineqlin.marginals)>-1e-8
    witness=[(int(i),float(sol.x[i])) for i in np.flatnonzero(sol.x[:-1]>1e-10)]
    return dict(pair=row['pair'],gain=-sol.fun,dual_upper=-dual,margin=margin,positive_variables=witness)

if __name__=='__main__':
    rows=json.loads(Path(__file__).with_name('results.json').read_text())
    print(json.dumps([optimize(r,margin) for margin in (0,0.001) for r in rows if r['oracle']['mixed_gain']>0],indent=1))
