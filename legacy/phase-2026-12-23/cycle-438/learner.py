"""Archived material investigator with coupled scientific updates and mandate rehearsal."""
import json,sys
from itertools import permutations,combinations
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parent.parent/'cycle-387'))
from organism import train,contexts

HERE=Path(__file__).resolve().parent
N=6
eye=np.eye(N)
edges=eye[:-1]+eye[1:]
alt=(-1.)**np.arange(N)


def transfer(beta,ys):
    return json.dumps(dict(archive=ys.tolist(),invariant=float(alt@beta)))


def restore(blob):
    row=json.loads(blob)
    return np.linalg.solve(np.vstack([edges,alt]),np.r_[row['archive'],row['invariant']])


def step(beta,k,label):
    x=edges[k]
    return beta+x*((label-x@beta)/2)


def physical_fit(cov,selection):
    X=edges[list(selection)]
    return np.linalg.solve(X@cov@X.T,X@cov).T


def main():
    d=np.random.default_rng(501).normal(size=(N,2));d[-1]*=2
    cov=d@d.T+.12*eye
    old=np.random.default_rng(502).multivariate_normal(np.zeros(N),cov,32)
    model,gain,base=train(old)
    base=np.round(base,12)
    assert np.isclose(gain,1)
    labels=edges@base
    path=HERE/'child.json'
    path.write_text(transfer(base,labels))
    protected=restore(path.read_text())
    private=restore(transfer(base-base[-1]*alt/alt[-1],labels))
    assert np.allclose(protected,base) and np.allclose(edges@private,labels) and abs(private[-1])<1e-10
    shifted=protected+eye[0]
    choice=min(combinations(range(5),2),key=lambda c:
        np.trace(model-physical_fit(model,c)@edges[list(c)]@model))
    print('learned initial assay',choice,'parent service weight',protected[-1])
    for name,mat,seed in [('familiar',cov,9381),('rotated',np.roll(cov,2,axis=(0,1)),9382)]:
        theta=np.random.default_rng(seed).multivariate_normal(np.zeros(N),mat,512)
        read=theta@edges.T
        early=read[:,choice]@physical_fit(model,choice).T
        direct=read[:,choice]@physical_fit(eye,choice).T
        full=read@physical_fit(model,range(5)).T
        print(name,'mse before, reset two, learned two, full five',
              *[round(np.mean((theta-v)**2),7) for v in (0,direct,early,full)])
        physical=full@contexts.T
        actual=theta@contexts.T
        benefit=(contexts@base)[None,:]
        target=np.where(physical+benefit>=0,1,-1)
        for passes in (0,1,12,80):
            weights=[shifted.copy(),protected.copy(),private.copy()]
            for _ in range(passes):
                for j in range(5):
                    weights=[step(b,j,labels[j]) for b in weights]
            for kind,b in zip(('stale','restored','private'),weights):
                actions=np.where(physical+b[-1]*contexts[:,-1]>=0,1,-1)
                harm=(actions*benefit<0)
                print(name,passes,kind,'weight,flips,adverse,founder_yield',
                      round(b[-1],9),np.sum(actions!=target),harm.sum(),
                      round(np.mean(actions*actual),8))
    # Construct the shortest evidence-preserving audit word without the response labels.
    best=[]
    for depth in range(1,6):
        for seq in permutations(range(5),depth):
            v=shifted.copy()
            for j in seq:v=step(v,j,labels[j])
            if abs(v[-1]-base[-1])>1e-12:best.append(seq)
        if best:break
    print('shortest discovered distinguishing word',best)


if __name__=='__main__':
    main()
