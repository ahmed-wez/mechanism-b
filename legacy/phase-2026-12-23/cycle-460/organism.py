"""Learn a two-block assay from standards, inherit it and branch to new online questions."""
import json,sys
from pathlib import Path
from itertools import combinations
import numpy as np
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'cycle-459'))
from pairing import compile_pairs
parent=json.loads((HERE.parent/'cycle-459/method.json').read_text())['obscure']
def probes(n):
    eye=np.eye(n)
    return list(eye)+[eye[i]+sgn*eye[j] for i,j in combinations(range(n),2) for sgn in (-1,1)]
def acquire():
    rng=np.random.default_rng(460);standards=rng.normal(size=(32,4));U=np.eye(4)
    first=np.stack([U[0]-U[1],U[2]-U[3]])
    y=U[0]+U[1]-U[2]-U[3]
    choices=[]
    for new in [None]+probes(4):
        rows=first if new is None else np.vstack([first,new])
        w=np.linalg.lstsq(standards@rows.T,standards@y,rcond=None)[0]
        err=np.max(abs(standards@rows.T@w-standards@y))
        if err<1e-9:choices.append((new,w))
    assert choices and all(v is not None for v,w in choices)
    v,w=choices[0];program=dict(read=v.astype(int).tolist(),combine=np.rint(w).astype(int).tolist())
    assert np.allclose(w,program['combine']) and np.allclose(w@np.vstack([first,v]),y)
    (HERE/'recipe.json').write_text(json.dumps(program))
    print('local candidates including no extra read',1+len(probes(4)),'successful',len(choices),'recipe',program)
    return json.loads((HERE/'recipe.json').read_text())
def assay(x,y,recipe):
    n=len(x);eye=np.eye(n)
    raw=compile_pairs(x,np.ones(n)/np.sqrt(n),parent)
    pairs=[(i,j) if x[i]==1 else (j,i) for i,j in raw]
    old=[eye[i]-eye[j] for i,j in pairs];rows=old.copy();coef=np.zeros(len(rows))
    pos=[];neg=[]
    for k,(i,j) in enumerate(pairs):
        if y[i]!=y[j]:coef[k]=y[i]
        elif y[i]==1:pos.append(k)
        else:neg.append(k)
    assert len(pos)==len(neg)
    for k,l in zip(pos,neg):
        ids=[*pairs[k],*pairs[l]]
        rows.append(np.array(recipe['read'])@eye[ids]);w=recipe['combine']
        coef[k]=w[0];coef[l]=w[1];coef=np.r_[coef,w[2]]
    return np.array(rows),coef,len(pos)+len(neg)
def extend(V,y):
    n=len(y);D=np.array([r for r in probes(n) if np.sum(r)==0])
    while True:
        Q=np.linalg.qr(V.T,mode='reduced')[0];z=y-Q@(Q.T@y)
        if np.linalg.norm(z)<1e-7:return V
        residual=D-(D@Q)@Q.T
        score=(residual@z)**2/np.maximum(np.sum(residual**2,axis=1),1e-12)
        j=np.argmax(score);assert score[j]>1e-10
        V=np.vstack([V,D[j]])
def run():
    recipe=acquire();rng=np.random.default_rng(4601)
    for n in (6,12,24):
        signed=np.array([1]*(n//2)+[-1]*(n//2))
        first_extras=[];total=[];errs=[]
        for _ in range(48):
            x=rng.permutation(signed);y=rng.permutation(signed)
            V,w,k=assay(x,y,recipe)
            theta=rng.normal(size=n);beta=rng.normal(size=n)
            errs.append(abs(w@(V@theta)-y@theta))
            assert np.allclose(w@V,y) and len(V)==n//2+k//2 and np.allclose(V@np.ones(n),0)
            first_extras.append(k//2)
            for j in range(2*n):
                y=rng.permutation(signed);V=extend(V,y)
                w=np.linalg.lstsq(V.T,y,rcond=None)[0]
                assert np.allclose(w@V,y) and abs(w@(V@theta)-y@theta)<1e-7
            total.append(len(V))
            assert len(V)==n-1 and np.linalg.matrix_rank(V)==len(V)
            W=np.vstack([V,np.eye(n)[0]]);h=np.ones(n)/np.sqrt(n)
            read=W@beta;weights=np.linalg.solve(W.T,h)
            assert np.isclose(weights@read,beta@h)
        print(n,'streams',len(total),'second question extra min/mean/max',min(first_extras),np.mean(first_extras),max(first_extras),
              'terminal counts',set(total),'largest learned two-question error',max(errs))
if __name__=='__main__':run()
