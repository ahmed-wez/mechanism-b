"""Compile mixed squared-error research into private sample weights, or bound its reach."""
from pathlib import Path
import json,sys
import numpy as np
from scipy.optimize import linprog
base=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(base/'cycle-340'))
from experiment import data,matrices
prior=json.loads((base/'cycle-341/results.json').read_text())

def design(a,t):
    x,z,y=matrices(a,t)
    return np.column_stack((x,z)),y

def poly(X,y,mode):
    n,d=X.shape
    pairs=[(i,j) for i in range(d) for j in range(i,d) if mode=='full' or i<3 or i==j]
    gram=np.array([X[:,i]*X[:,j] for i,j in pairs])
    A=np.vstack((gram,(X*y[:,1,None]).T))
    p=A.mean(1)
    delta=np.r_[np.zeros(len(gram)),X.T@(y[:,0]-y[:,1])/n]
    return A,p,delta

def solve(X,y,w,mode):
    A,p,delta=poly(X,y,mode)
    n=len(X)
    # q_i are probabilities. Dual hyperplane prices certify the largest weight.
    m=linprog(np.r_[np.zeros(n),-1.],A_eq=np.column_stack((A,-delta)),b_eq=p,
              bounds=[(0,None)]*n+[(0,1)],method='highs')
    assert m.success,m.message
    cap=m.x[-1]
    dual=m.eqlin.marginals
    # The maximum ray endpoint is also bounded by any linear support function.
    v=dual
    bound=1.
    if v@delta>1e-9:
        bound=min(1.,float((max(v@A)-v@p)/(v@delta)))
    assert abs(bound-cap)<1e-5,(bound,cap)
    result=dict(cap=cap,dual_cap=bound)
    if cap+1e-7<w:return result,None
    # Minimize largest sampling density n*q_i. Uniform sampling costs density one.
    b=linprog(np.r_[np.zeros(n),1.],A_eq=np.column_stack((A,np.zeros(len(p)))),b_eq=p+w*delta,
              A_ub=np.column_stack((np.eye(n),-np.ones(n)/n)),b_ub=np.zeros(n),
              bounds=(0,None),method='highs')
    assert b.success,b.message
    q=np.maximum(b.x[:-1],0)
    result.update(max_density=b.x[-1],effective_n=1/(q@q),residual=max(abs(A@q-p-w*delta)))
    return result,q

def fit(X,target,q):
    opts=[]
    for j in range(3,X.shape[1]):
        F=X[:,[0,1,2,j]]
        coef=np.linalg.lstsq(F*np.sqrt(q[:,None]),target*np.sqrt(q),rcond=None)[0]
        opts.append((sum(q*(target-F@coef)**2),j,coef))
    return min(opts,key=lambda v:v[0])

def assess(X,y,fold,k,proposal,w):
    tr=fold==k;te=fold==(k+2)%3
    uniform=np.ones(sum(tr))/sum(tr)
    _,j,theta=fit(X[tr],y[tr]@np.array([w,1-w]),uniform)
    _,p,coef=fit(X[tr],y[tr,1],proposal)
    ref=X[te][:,[0,1,2,j]]@theta
    pred=X[te][:,[0,1,2,p]]@coef
    return dict(reference=j-3,weighted=p-3,max_prediction_diff=max(abs(pred-ref)),
                reference_loss=np.mean((ref[:,None]-y[te])**2,axis=0).tolist(),
                weighted_loss=np.mean((pred[:,None]-y[te])**2,axis=0).tolist())

def run(path):
    a,f=data(path);out=[]
    for k,row in enumerate(prior):
        wt=row['parent']['weight']
        for t in range(2):
            w=wt if t==0 else row['child']['renewed_objective']['weight']
            X,y=design(a,t);tr=f==k
            r=dict(rotation=k+1,stage=t,n=int(tr.sum()),weight=w)
            for mode in ['full','recipes']:
                info,q=solve(X[tr],y[tr],w,mode)
                r[mode]=info
                if q is not None:r[mode]['deploy']=assess(X,y,f,k,q,w)
                if mode=='recipes' and t==0:inherited=q
            if t==1 and inherited is not None:r['transfer']=assess(X,y,f,k,inherited,wt)
            out.append(r)
    return out
if __name__=='__main__':print(json.dumps(run(sys.argv[1]),indent=2))
