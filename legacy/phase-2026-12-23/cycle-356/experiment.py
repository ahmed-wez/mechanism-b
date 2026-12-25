"""Learn a calibration procedure from a predecessor's measured input-output Jacobian."""
import json
from itertools import combinations_with_replacement
import numpy as np
from sklearn.datasets import load_digits
from sklearn.linear_model import LogisticRegression

N=64
class Camera:
    def __init__(self,seed,clip=None):
        rng=np.random.default_rng(seed)
        self.left=rng.permutation(N)
        self.right=self.left.copy()
        self.right[::2]=rng.integers(N,size=N//2)
        self.clip=clip
        self.calls=0
    def expose(self,x):
        self.calls+=1
        y=(x[...,self.left]+x[...,self.right])/2
        return y if self.clip is None else np.minimum(y,self.clip)

def reset(cam):
    # 65 exposures including the zero offset check.
    zero=cam.expose(np.zeros(N))
    return np.stack([(cam.expose(x)-zero)/16 for x in 16*np.eye(N)]),zero

def make_family(matrix):
    # Learn nonzero coefficient multisets; generalize positions by exchangeability.
    profiles={tuple(sorted(column[column!=0])) for column in matrix.T}
    return expand(profiles)

def expand(profiles):
    rows=[]
    for weights in sorted(profiles):
        if len(weights)==1:
            rows.extend(np.eye(N)*weights[0])
        elif len(weights)==2 and weights[0]==weights[1]:
            for i,j in combinations_with_replacement(range(N),2):
                if i!=j:
                    row=np.zeros(N);row[[i,j]]=weights[0];rows.append(row)
        else:
            raise ValueError('unrepresented response family')
    return np.array(rows)
def compile_design(family,bank):
    # Choose a frame that separates the most still-indistinguishable candidate pairs.
    possible=(2*bank@family.T).astype(int)
    group=np.zeros(len(family),int)
    selected=[]
    while len(np.unique(group))<len(group):
        def partition(j):
            return np.unique(group*33+possible[j],return_inverse=True,return_counts=True)[1:]
        candidates=[j for j in range(len(bank)) if j not in selected]
        best=min(candidates,key=lambda j:sum(partition(j)[1]**2))
        updated,_=partition(best)
        if np.array_equal(updated,group):raise RuntimeError('insufficient experimental library')
        group=updated
        selected.append(best)
    return selected

def calibrate(cam,bank,family,order=None):
    predicted=(2*bank@family.T).astype(int)
    pools=[np.arange(len(family)) for _ in range(N)]
    used=[]
    while any(len(p)>1 for p in pools):
        if order is not None:
            q=order[len(used)]
        else:
            # Matched direct design can adapt to the actual unresolved output channels.
            def remaining(j):
                return sum(np.sum(np.bincount(predicted[j,p])**2)/len(p) for p in pools if len(p)>1)
            q=min((j for j in range(len(bank)) if j not in used),key=remaining)
        obs=2*cam.expose(bank[q])
        pools=[p[predicted[q,p]==v] for p,v in zip(pools,obs)]
        used.append(q)
        if any(len(p)==0 for p in pools):return None,used
    return np.stack([family[p[0]] for p in pools],axis=1),used

X,y=load_digits(return_X_y=True)
split=np.random.default_rng(354).permutation(len(y))
train=split[:1060];test=split[1360:]
def evaluate(cam,matrix,cap=16):
    xtrain=np.minimum(X[train]@matrix,cap)/16
    xservice=cam.expose(X[test])/16
    p=LogisticRegression(C=10,max_iter=1000).fit(xtrain,y[train]).predict_proba(xservice)
    release=p[:,[8,9]].sum(1)<1/9
    protected=np.isin(y[test],[8,9])
    good=int(sum(release&~protected));bad=int(sum(release&protected))
    return dict(correct=int(sum(p.argmax(1)==y[test])),useful=good,harmful=bad,utility=good-8*bad)
def run():
    cam=Camera(356)
    matrix,zero=reset(cam)
    assert not np.any(zero)
    family=make_family(matrix)
    bank=np.random.default_rng(980).integers(0,17,size=(64,N))
    selected=compile_design(family,bank)
    # Transfer the actual physical frames and inferred coefficients, not a target map.
    packet=json.loads(json.dumps(dict(frames=bank[selected].tolist(),
        profiles=sorted({tuple(sorted(col[col!=0])) for col in matrix.T}))))
    frames=np.array(packet['frames'])
    profiles={tuple(p) for p in packet['profiles']}
    inherited=expand(profiles)
    outputs={}
    for seed in (357,358,359):
        results={}
        for method in ('inherited','direct','random','reset','frozen','identity'):
            sensor=Camera(seed)
            if method=='inherited':m,_=calibrate(sensor,frames,inherited,list(range(len(frames))))
            if method=='direct':m,_=calibrate(sensor,bank,family)
            if method=='random':m,_=calibrate(sensor,bank,family,list(range(len(bank))))
            if method=='reset':m,_=reset(sensor)
            if method=='frozen':m=matrix
            if method=='identity':m=np.eye(N)
            spent=sensor.calls
            independent=Camera(seed)
            error=float(np.abs(independent.expose(np.eye(N))-m).max())
            results[method]=dict(frames=spent,error=error,**evaluate(sensor,m))
        outputs[seed]=results
    clipped=Camera(357,clip=11)
    m,reads=calibrate(clipped,frames,inherited,list(range(len(frames))))
    assert m is None
    return dict(profiles=packet['profiles'],family=len(family),indices=selected,seed_results=outputs,
                clip_detection=len(reads),calibration=cam.calls)
if __name__=='__main__':print(json.dumps(run(),indent=2))
