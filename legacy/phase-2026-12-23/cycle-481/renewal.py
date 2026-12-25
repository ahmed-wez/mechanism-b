"""Erase an update error through genuinely new scientific observations, without a trusted old score."""
from itertools import combinations
import json
import numpy as np
from study import HERE,K,mu,train,test,r,signatures,plan,predict,base,levels
def run():
    ids=plan(3);u=[j for j in range(8) if j not in ids]
    W=np.linalg.solve(K[np.ix_(ids,ids)],K[np.ix_(ids,u)]).T
    C=K[np.ix_(u,u)]-W@K[np.ix_(ids,u)]
    # Minimal-dimensional real-valued linear measurement space.
    L=np.linalg.solve(C,W).T
    rank=int(np.linalg.matrix_rank(W))
    assert rank==len(ids)
    def residual(A):
        if not len(A):return W
        return W-C@A.T@np.linalg.solve(A@C@A.T,A@W)
    errs={}
    for k in range(len(u)+1):
        errs[k]=min(np.linalg.norm(residual(np.eye(len(u))[list(sel)]),ord='fro') for sel in combinations(range(len(u)),k))
    assert errs[len(u)-1]>.01 and errs[len(u)]<1e-10 and np.linalg.norm(residual(L))<1e-10
    # Check that an arbitrary representative with this common posterior covariance
    # suffices to synthesize the repair space: sign changes on read columns preserve it.
    group=[s for s in signatures if len(set(s[u]))==1]
    target=r[test][:,u]
    correction=C@L.T@np.linalg.inv(L@C@L.T)
    forecasts=[]
    for s in group:
        start=predict(s,ids)[test][:,np.array(u)+1]-base[test][:,np.array(u)+1]
        forecasts.append(start+(target@L.T-start@L.T)@correction.T)
    maxgap=max(float(np.max(np.abs(f-forecasts[0]))) for f in forecasts)
    assert maxgap<1e-9
    return dict(unread=u,rank=rank,singular_values_W=np.linalg.svd(W,compute_uv=False).tolist(),
                norm_precision_rows=np.linalg.norm(L.T,axis=1).tolist(),min_residual_by_coordinate_budget=errs,
                mixed_rows=L.tolist(),all_cases=len(test)*len(u)*len(group),
                max_disagreement_after_mixed_reads=maxgap,rmse_after=float(np.sqrt(np.mean((forecasts[0]-target)**2))))
if __name__=='__main__':print(json.dumps(run(),indent=2))
