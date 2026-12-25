"""Enumerate noisy joint handoffs; compute optimal subsequent adaptive scientific service."""
from pathlib import Path
import itertools,sys,json
from functools import lru_cache
import numpy as np
D=Path(__file__).resolve().parent
sys.path.insert(0,str(D.parent/'cycle-314'))
from succession import B,W,Z,models,physical
def lift(q):
    p=np.zeros(256);p[Z]=p[255-Z]=q/2;return p
mask=B[Z,0]^B[Z,3]
like=np.array([models[:,mask==y].sum(1) for y in (0,1)])
fy=like.mean(1);hy=np.array([physical[mask==y].sum() for y in (0,1)])
q=[lift(row@models/row.sum()) for row in like];held=lift(physical)
targets=[B[:,1:],B[:,1:]^B[:,0,None]]
# Conditional signed bit masses. Baseline 1/2 plus agreement with signed majority.
cells=np.array([[[(B[:,k]==v)&(B[:,j]==z) for z in (0,1)] for j in range(8)] for k in range(8) for v in (0,1)])
def moment(p,t):return np.einsum('ijzw,wb->ijzb',cells,p[:,None]*(2*t-1),optimize=True)
M=np.array([[moment(p,t) for t in targets] for p in q])
T=np.array([moment(held,t) for t in targets])
noise=np.array([[7**(3-(r^a).bit_count()) for r in range(8)] for a in range(8)])
states=np.arange(4)
@lru_cache(None)
def receiver(weights):
    wt=np.array(weights).reshape(2,2)*fy/2
    post=wt/wt.sum();g=int(post[1].sum()>0.5+1e-13)
    common=np.einsum('gy,ygijzb->ijzb',post,M)
    fixed=np.einsum('y,yijzb->ijzb',post.sum(0),M[:,g])
    results=[]
    for signs in (fixed,common):
        opt=np.abs(signs).sum(axis=(2,3))
        opt[np.arange(16),np.arange(16)//2]=-1
        second=np.argmax(np.round(opt,12),axis=1)
        first=int(np.argmax(np.round(opt[np.arange(16),second].reshape(8,2).sum(1),12)))
        idx=[2*first,2*first+1];nxt=second[idx]
        act=np.where(signs[idx,nxt]>1e-13,1,-1)
        def calc(moment):return .5+float((moment[idx,nxt]*act).sum())/14
        fit=np.array([[calc(M[y,k]) for k in range(2)] for y in range(2)])
        actual=np.array([calc(t) for t in T])
        results.append((fit,actual))
    return g,post,results
def run(code):
    C=noise[list(code)].T;fidelity=info=conditional=0.;fit=np.zeros((2,2,2));real=np.zeros_like(fit);honest=True
    for r,weights in enumerate(C):
        g,post,actions=receiver(tuple(weights))
        f=weights.reshape(2,2)*fy/512
        h=weights.reshape(2,2)*hy/512
        fidelity+=f[g].sum()/2
        ey=post.sum(0)
        info+=f.sum()/2*np.sum(ey*np.log2(ey/fy))
        for k in (0,1):
            py=post[k]/post[k].sum()
            conditional+=f[k].sum()/2*np.sum(py*np.log2(py/fy))
            if r in code[2*k:2*k+2] and g!=k:honest=False
        for i,(grades,actual) in enumerate(actions):
            fit[i]+=f@grades
            real[i]+=h.sum(1)[:,None]*actual
    return dict(code=code,honest=honest,fidelity=fidelity,evidence_bits=info,given_goal_bits=conditional,
                fit=fit.tolist(),held=real.tolist(),direct=(fit[1,0,0]+fit[1,1,1])/2,
                compiled=(fit[0,0,0]+fit[0,1,1])/2)
def representatives():
    # Remove word translations and coordinate permutations, preserving source labels.
    perms=list(itertools.permutations(range(3)))
    for tail in itertools.product(range(8),repeat=3):
        orbit={tuple(sum(((v>>i)&1)<<p[i] for i in range(3)) for v in tail) for p in perms}
        if tail==min(orbit):yield (0,*tail),len(orbit)*8
def main():
    rows=[]
    for code,n in representatives():
        row=run(code);row['multiplicity']=n;rows.append(row)
    assert sum(r['multiplicity'] for r in rows)==4096
    assert sum(r['multiplicity'] for r in rows if len(set(r['code']))==4)==1680
    (D/'results.json').write_text(json.dumps(rows)+'\n')
    for group in (rows,[r for r in rows if len(set(r['code']))==4 and r['honest']]):
        for metric in ('fidelity','evidence_bits','direct','compiled'):
            b=max(group,key=lambda r:r[metric])
            print(metric,b['code'],*[round(b[k],6) for k in ('fidelity','evidence_bits','direct','compiled')])
if __name__=='__main__':main()
