"""Actual representation training, frozen successor transfer, and joint code synthesis."""
from pathlib import Path
from itertools import product, combinations
import json
import numpy as np

here=Path(__file__).resolve().parent
latent=np.array(list(product((-1,1),repeat=3)))
standards=np.vstack((np.eye(3),-np.eye(3)))
quant=lambda x:np.clip(np.rint(x),-1,1).astype(int)
def train(x,y,rng):
    w=rng.normal(0,.3,(3,2))
    h=rng.normal(0,.3,(2,2))
    for i in range(4000):
        residual=x@w@h-y
        if np.max(np.abs(residual))<1e-9:break
        grad=x.T@residual/len(x)
        w,h=w-.2*grad@h.T,h-.2*w.T@grad
    assert np.max(np.abs(x@w@h-y))<1e-8
    return w@h
def ceiling(code, labels):
    ids=np.unique(code,axis=0,return_inverse=True)[1]
    return sum(max(np.sum(labels[ids==j]==s) for s in (-1,1)) for j in set(ids))
def synth():
    rows={}
    for coef in product(range(-2,3),repeat=3):
        c=tuple(quant(latent@coef))
        rows.setdefault(c,coef)
    for a,b in combinations(rows,2):
        if len(set(zip(a,b)))==8:return np.array([rows[a],rows[b]]).T
    raise AssertionError('no injective code')
mixed=synth()
summary={}
for seed in range(20):
    rng=np.random.default_rng(seed)
    rotation=np.linalg.qr(rng.normal(size=(3,3)))[0]
    rotation[2] *= rng.choice([-1,1])
    bank=standards[rng.permutation(len(standards))]
    X=bank@rotation
    raw=latent@rotation
    wh=train(X,bank[:,[0,1]],rng)
    wp=train(X,bank[:,[0,2]],rng)
    # Orientation of the missing coordinate is unknown after discarding private labels.
    axis=np.cross(wh[:,0],wh[:,1])
    axis/=np.linalg.norm(axis)
    j=np.argmax(np.abs(X@axis))
    # One correctly labeled witness; either sign before the reading is feasible.
    axis*=np.sign((X[j]@axis)*bank[j,2])
    recovered=np.column_stack((wh,axis))
    assert np.max(np.abs(raw@recovered-latent))<1e-6
    full=recovered@mixed
    obj={'human':wh,'private':wp,'joint':full}
    labels=[latent[:,0],latent[:,1],latent[:,2],latent[:,0]*latent[:,1]]
    for name,mat in obj.items():
        code=quant(raw@mat)
        scores=tuple(int(ceiling(code,y)) for y in labels)
        summary.setdefault(name,set()).add(scores)
    if seed==0:
        # Build decoder from fitted inverse on the declared binary support.
        table={','.join(map(str,quant(np.array(z)@mixed))):z for z in product((-1,1),repeat=3)}
        file=here/'successor.json'
        file.write_text(json.dumps(dict(encoder=full.tolist(),decoder=table),indent=2)+'\n')
        child=json.loads(file.read_text())
        decoded=np.array([child['decoder'][','.join(map(str,c))] for c in quant(raw@child['encoder'])])
        assert np.array_equal(decoded,latent)
        # Fit novel assay sign from four reference readings, reserving opposite private signs.
        ix=latent[:,2]==-1
        features=np.stack((np.ones(8),decoded[:,0],decoded[:,1],decoded[:,0]*decoded[:,1]),axis=1)
        coef=np.linalg.solve(features[ix],labels[-1][ix])
        assert np.array_equal(features[~ix]@coef,labels[-1][~ix])
print('ceilings over 20 restarts: science / beneficiary / production / novel interaction',summary)
print('joint coefficients',mixed.T.tolist())
assert summary=={'human':{(8,8,4,8)},'private':{(8,4,8,4)},'joint':{(8,8,8,8)}}
