"""Least reweighting of an out-of-sample deployment population that reverses a founder comparison."""
from pathlib import Path
import sys,json
import numpy as np
from scipy.optimize import linprog
from scipy.sparse import eye,hstack,vstack,csr_matrix
sys.path.insert(0,str(Path(__file__).resolve().parent.parent/'cycle-123'))
from synthesis import scenes,fit
def optimize(gaps):
    n,k=gaps.shape
    # Each state's probability is at most cap/n; minimize cap. Admission uses weak preference.
    upper=hstack((eye(n),-np.ones((n,1))/n)).tocsr()
    pay=hstack((-csr_matrix(gaps.T),csr_matrix((k,1))))
    eq=csr_matrix([[1]*n+[0]])
    p=linprog([0]*n+[1],A_ub=vstack((upper,pay)),b_ub=np.zeros(n+k),A_eq=eq,b_eq=[1])
    if not p.success:raise RuntimeError(p.message)
    w=p.x[:-1]
    assert abs(w.sum()-1)<1e-8 and min(w@gaps)>-1e-8
    dual=-p.ineqlin.marginals[n:]
    # For a feasible w the nonnegative weighted constraint slack yields the dual bound.
    # More generally the mass equality has multiplier t instead of one.
    # Use the actual mass equality multiplier t: t <= cap*E[(t+lambda*g)_+].
    t=p.eqlin.marginals[0]
    assert abs(np.maximum(t+gaps@dual,0).mean()-1)<1e-7
    assert abs(t-p.fun)<1e-7
    return p.fun,w,dual,t
def measure(seed,childs):
    d=scenes(seed,2048,-.5,.25,True)
    acts=np.array([c.act(d) for c in childs])
    h=acts[1];t=d[:,3]
    indices=[0,2,3]
    gaps=((acts[indices]-t)**2-(h-t)**2).T
    return d,h,gaps
def main():
    children=fit(scenes(0,128,-.5,.25))
    d,h,g=measure(39801,children)
    # Predeclare a small positive private margin for every comparator.
    margin=.00001
    cap,w,v,t=optimize(g-margin)
    score=t+(g-margin)@v
    # Deploy the learned selection rule, not the oracle LP weights, on new draws.
    # Positive-score states reach the cap; the cutoff depends on the outcome T.
    # This is a labeled population shift, not usable pre-decision information.
    rows=[]
    for seed in [39801,39802,39803,39804]:
        data,act,gaps=measure(seed,children)
        keep=t+(gaps-margin)@v>1e-7
        rows.append(dict(seed=seed,retained=int(sum(keep)),gaps=gaps[keep].mean(axis=0).tolist(),
                         natural=gaps.mean(axis=0).tolist()))
    # More expressive private alternative learns the conditional mean among selected cases.
    # Split selection/training and evaluation by seed; current mandate excluded for blind repair.
    data,act,gaps=measure(39802,children);sel=t+(gaps-margin)@v>1e-7
    x=data[sel];coefs=[]
    for cols in [(0,1),(0,1,2)]:
        coefs.append(np.linalg.lstsq(x[:,cols],x[:,3],rcond=None)[0])
    fitted_care=fit(x)[1]
    calibrated=children[3]
    full=measure(39802,children)[0]
    ordinary=np.linalg.lstsq(full[:,:2],full[:,3],rcond=None)[0]
    def estimate_gap(data):
        production=data[:,:2]@ordinary
        return (calibrated.act(data)-production)**2-(children[1].act(data)-production)**2
    cutoff=np.quantile(estimate_gap(full),1-1/cap)
    comparison=[]
    for seed in (39803,39804):
        data,act,gaps=measure(seed,children);sel=t+(gaps-margin)@v>1e-7
        x=data[sel];y=x[:,3];a=act[sel]
        losses=[np.mean((x[:,cols]@b-y)**2) for cols,b in zip([(0,1),(0,1,2)],coefs)]
        pre=estimate_gap(data)>=cutoff
        comparison.append(dict(seed=seed,prospective_count=int(sum(pre)),
                               prospective_gap=float(gaps[pre,2].mean()),
                               refitted_care=float(np.mean((fitted_care.act(x)-y)**2)),
                               objective_loss=np.mean((a-y)**2),blind=losses[0],late_private=losses[1]))
    return dict(weight=children[1].coeff[2],cap=cap,margin=margin,weighted_gaps=(w@g).tolist(),
                dual=v.tolist(),threshold=t,positive=int(sum(score>1e-7)),boundary=int(sum(abs(score)<=1e-7)),
                replications=rows,retrained=comparison,coefs=[b.tolist() for b in coefs])
if __name__=='__main__':print(json.dumps(main(),indent=2))
