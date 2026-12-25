"""Infer the private weights that complete parental scientific choices can exclude."""
from pathlib import Path
from functools import lru_cache
import sys,json
import numpy as np
from scipy.optimize import linprog
D=Path(__file__).resolve().parent
sys.path.insert(0,str(D.parent/'cycle-311'))
from validate import B,H,P
sys.path.insert(0,str(D.parent/'cycle-288'))
from inheritance import fit,physical
parents=json.loads((D.parent/'cycle-288/results.json').read_text())['stages']
log=[tuple(t) for t in parents[1]['log']+json.loads((D.parent/'cycle-312/results.json').read_text())['new_records']]
def law(n):
    # Integer masses for exact uniform completions, including one unit of symmetric smoothing.
    w=np.ones(256,dtype=np.int64)
    for mask,value in log[:n]:
        idx=(np.arange(256)&mask)==value
        assert 256%idx.sum()==0
        w[idx]+=256//idx.sum()
    return w
def branch(w):
    return np.array([[[[(w*(B[:,k]==v))@(target if a else 1-target) for a in (0,1)] for v in (0,1)] for k in range(8)] for target in (H,P)])
def scores(f,k,act):
    return f[:,k,np.arange(2)[:,None],act,np.arange(7)].sum(1)
def best(f,x):
    vals=f[0]+(f[1]-f[0])*x
    acts=(vals[:,:,1,:]>vals[:,:,0,:])
    totals=np.maximum(vals[:,:,1,:],vals[:,:,0,:]).sum((1,2))
    k=int(np.argmax(totals))
    return k,acts[k].astype(int)
def teacher(f,goal):
    # Lexicographic secondary score, with the rival objective breaking all primary ties.
    scale=int(f.max())*15+1
    return best(np.stack([f[goal]*scale+f[1-goal],f[goal]*scale+f[1-goal]]),np.zeros(7))
def optimize(examples,c):
    rows=[];limits=[]
    for _ in range(200):
        sol=linprog(-c,A_ub=np.array(rows) if rows else None,b_ub=limits if rows else None,bounds=[(0,1)]*7)
        assert sol.success
        x=sol.x;ok=True
        for f,old in examples:
            new=best(f,x);diff=scores(f,*new)-scores(f,*old)
            normal=diff[1]-diff[0];rhs=-diff[0].sum()
            if normal@x>rhs+1e-7:
                rows.append(normal);limits.append(rhs);ok=False
        if ok:return x
    raise RuntimeError('cut limit')
def integer_interval(f,old):
    # Enumerate words directly rather than using the optimizer's separating oracle.
    words=(np.arange(128)[:,None]>>np.arange(7))&1
    totals=[]
    for target in f:
        clauses=[]
        for k in range(8):
            a,b=[np.where(words,target[k,v,1],target[k,v,0]).sum(1) for v in (0,1)]
            clauses.append(a[:,None]+b[None,:])
        totals.append(np.stack(clauses))
    h,p=totals;s=scores(f,*old).sum(1);dh=h-s[0];dp=p-s[1]
    assert dh.max()==0
    from fractions import Fraction
    eligible=dp>0
    if not np.any(eligible):return Fraction(1)
    pos=np.argmax(np.where(eligible,dp/np.maximum(-dh,1),-1))
    return Fraction(int(-dh.flat[pos]),int(dp.flat[pos]-dh.flat[pos]))
def main():
    sizes=[36,72,75,78,81,84];out=[]
    for g in (0,1):
        examples=[];limits=[]
        for n in sizes:
            f=branch(law(n))[[g,1-g]]
            r=teacher(f,0);examples.append((f,r));limits.append(integer_interval(f,r))
        x=optimize(examples,np.ones(7));units=np.eye(7)
        row=dict(goal=g,uniform=str(min(limits)),per_handoff=[str(i) for i in limits],mean=float(x.mean()),witness=x.tolist(),coordinate=[float(uc@optimize(examples,uc)) for uc in units])
        print(row,flush=True);out.append(row)
    (D/'results.json').write_text(json.dumps(out,indent=2)+'\n')
if __name__=='__main__':main()
