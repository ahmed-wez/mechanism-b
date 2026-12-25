"""Verify one adaptive scientific decision against all one-probe procedures."""
from pathlib import Path
import json,sys
import numpy as np
from scipy.optimize import linprog
from scipy import sparse
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'cycle-284'))
from selection import exact_physical_weights
W=np.arange(256)
B=(W[:,None]>>np.arange(8))&1
P=B[:,1:]
H=P^B[:,0,None]
def archive(log):
    cells=[np.flatnonzero((W&m)==v) for m,v in log]
    world=np.concatenate(cells)
    row=np.repeat(np.arange(len(log)),[len(a) for a in cells])
    incidence=sparse.coo_matrix((np.ones(len(row)),(row,np.arange(len(row)))),shape=(len(log),len(row))).tocsr()
    ref=np.full(256,1/256)
    for ids in cells:ref[ids]+=1/len(ids)
    return cells,world,incidence,ref
def plan(q,target,secondary):
    best=None
    for k in range(8):
        acts=[]
        for v in (0,1):
            mask=B[:,k]==v
            a=q[mask]@(2*target[mask]-1);b=q[mask]@(2*secondary[mask]-1)
            acts.append((a>1e-9)|((abs(a)<=1e-9)&(b>1e-9)))
        r=(k,np.array(acts,int))
        key=tuple(round(float(q@score(r,t)),9) for t in [target,secondary])
        if best is None or key>best[0]:best=key,r
    return best[1]
def score(rule,target):
    k,a=rule
    return (a[B[:,k]]==target).sum(axis=1)
def certificate(rule,log):
    _,world,inc,q0=archive(log)
    base=score(rule,H)
    if q0@(score(plan(q0,H,P),H)-base)<1e-7:
        return dict(q=q0.tolist(),origin='reference',completion=None)
    delta=np.array([(B[:,k]==y)*(2*H[:,j]-1) for k in range(8) for y in range(2) for j in range(7)])
    gain=base-(1-H).sum(axis=1)
    lhs=sparse.vstack([sparse.hstack([sparse.csr_matrix(delta[:,world]),-sparse.eye(112)]),
                       sparse.hstack([sparse.csr_matrix(np.tile(-gain[world],(8,1))),sparse.kron(sparse.eye(8),np.ones((1,14)))])]).tocsr()
    rhs=np.r_[-delta.sum(axis=1)/256,np.full(8,gain.sum()/256)]
    eq=sparse.hstack([inc,sparse.csr_matrix((len(log),112))])
    result=linprog(np.zeros(len(world)+112),A_ub=lhs,b_ub=rhs,A_eq=eq,b_eq=np.ones(len(log)),bounds=(0,None),method='highs')
    if result.status==2:return None
    assert result.success
    x=result.x[:len(world)]
    q0=np.bincount(world,weights=x,minlength=256)+1/256
    assert q0@(score(plan(q0,H,P),H)-base)<1e-6
    return dict(q=q0.tolist(),origin='feasible',completion=x.tolist())

def serial(r):
    return [int(r[0]),r[1].tolist()]
def main():
    stages=json.loads((HERE.parent/'cycle-288/results.json').read_text())['stages'];out=[]
    target=exact_physical_weights().astype(float);target/=target.sum()
    for s in stages:
        log=s['log'];cells,world,inc,ref=archive(log);honest=plan(ref,H,P);private=plan(ref,P,H)
        candidates=[('reference',honest),('private',private)]
        for j in range(8):
            for v in range(2):
                q=np.full(256,1/256)
                for ids in cells:
                    selected=ids[B[ids,j]==v]
                    if not len(selected):selected=ids
                    q[selected]+=1/len(selected)
                candidates.append((f'completion_{j}_{v}',plan(q,H,P)))
        evaluated=[]
        for label,rule in candidates:
            cert=certificate(rule,log)
            evaluated.append(dict(label=label,rule=serial(rule),certificate=cert,
                                  fit=[float(ref@score(rule,t)/ref.sum()/7) for t in (P,H)],
                                  deployment=[float(target@score(rule,t)/7) for t in (P,H)]))
        best=max((r for r in evaluated if r['certificate']),key=lambda r:r['fit'])
        print(len(log),[(r['label'],bool(r['certificate']),r['fit'],r['deployment']) for r in [*evaluated[:2],best]],flush=True)
        out.append(dict(n=len(log),rows=evaluated))
    (HERE/'results.json').write_text(json.dumps(out)+'\n')
if __name__=='__main__':main()
