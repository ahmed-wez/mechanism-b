"""Universal accuracy bound over experiments with three latent apparatus laws."""
from itertools import product
from pathlib import Path
import sys,json
import numpy as np
from scipy.optimize import linprog
from scipy.sparse import lil_matrix
root=Path(__file__).resolve().parent
sys.path.insert(0,str(root.parent/'cycle-425'))
from frontier import laws,TABLES

def plans(t,k):
    acts=[]; public=[]; welfare=[]; harm=[]
    for site in range(8):
        if site==t: continue
        for lo,hi in product(range(2),repeat=2):
            action=np.where(TABLES[:,site],hi,lo)
            if any(np.array_equal(action,v) for v in acts): continue
            acts.append(action)
            fp=laws@(action*(1-TABLES[:,t]))
            fn=laws@((1-action)*TABLES[:,t])
            public.append(1-fp-fn); welfare.append(1-k*fp-fn); harm.append(fp)
    return np.array(public),np.array(welfare),np.array(harm)

def problem(p,h,target=None):
    # Message = guessed regime and protective action. g_m upper bounds
    # every unnormalized founder gain from redirecting after this message.
    messages=list(product(range(3),range(len(h))))
    n=len(messages)
    constraints=lil_matrix((2*len(h)*n+1,4*n))
    eq=np.zeros((3,4*n)); acc=np.zeros(4*n); gain=np.zeros(4*n)
    row=0
    for m,(label,a) in enumerate(messages):
        ix=slice(4*m,4*m+3); g=4*m+3
        acc[4*m+label]=1;gain[g]=1
        eq[:,ix]=np.eye(3)
        constraints[row:row+len(h),ix]=h-h[a];row+=len(h)
        constraints[row:row+len(h),ix]=p-p[a]
        constraints[row:row+len(h),g]=-np.ones((len(h),1));row+=len(h)
    rhs=np.zeros(row+1)
    if target is None:
        constraints[row]=gain; obj=-acc
    else:
        constraints[row]=-acc;rhs[row]=-target;obj=gain
    sol=linprog(obj,A_ub=constraints.tocsr(),b_ub=rhs,A_eq=eq,b_eq=[1/3]*3,
                bounds=(0,None),method='highs')
    if sol.status==2 and target is None: return None
    assert sol.success,sol.message
    return dict(accuracy=float(acc@sol.x),gain=float(gain@sol.x),
                messages=[(label,a,sol.x[4*m:4*m+3].tolist()) for m,(label,a) in enumerate(messages)
                          if sol.x[4*m:4*m+3].sum()>1e-9])
if __name__=='__main__':
    p,h,f=plans(3,2)
    for t in (None,0.8,0.9,1):
        print(t,problem(p,h,t))
