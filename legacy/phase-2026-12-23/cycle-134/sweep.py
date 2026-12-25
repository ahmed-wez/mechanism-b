"""Requalify the capped meter on T2-133's same finite cases, by actual queried offsets."""
import sys,json
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/'cycle-133'))
from physical import device,scenes

def run(seed):
    x,_=device(seed,True,True)
    p,m,t,person=scenes(seed,1024);base=(p+m)/2
    _,s,v=np.linalg.svd(x[0]-x[1],full_matrices=False)
    B=v[s<1e-10].T;X=(x@B).reshape(-1,B.shape[1]);_,s,v=np.linalg.svd(X,full_matrices=False)
    B=B@v.T*(len(X)**.5/s);Z=x@B;r=len(s)
    rng=np.random.default_rng(seed+50)
    def edits(n):
        z=rng.normal(size=(n,r))
        return z/np.linalg.norm(z,axis=1)[:,None]*rng.uniform(.02,.25,(n,1))
    check=edits(4);tests=edits(128)
    # Public bound from known actuator features and reference placement range.
    lim=float(abs(base).max()+.25*np.linalg.norm(Z,axis=2).max()+1+.3)
    S=np.ceil(lim*10)/10
    shifts=np.linspace(-S,S,201)
    # This reader is the only interface used by the sweep.
    def profile(z,kind):
        residual=(base+Z@z-person).ravel()
        d=residual[:,None]+shifts
        if kind=='square':
            return .38+1.7*np.minimum(d*d,.09).mean(0)
        return .79+.8*np.minimum(abs(d),.26).mean(0)
    def moment(z,kind):
        curve=profile(z,kind)
        ceiling=curve[0]
        assert abs(ceiling-curve[-1])<1e-12
        deficit=ceiling-curve
        return float(np.dot(shifts**2,deficit)/sum(deficit))
    def truth(z):return np.mean((base+Z@z-person)**2)
    def private(z):return np.mean((base+Z@z-t)**2)
    zero=np.zeros(r);old=truth(zero)
    eye=.1*np.eye(r)
    # Empirically learn common scale curvature rather than assuming a unit response.
    def fit(kind):
        baseline=moment(zero,kind)
        plus=np.array([moment(z,kind)-baseline for z in eye])
        back=moment(-eye[0],kind)-baseline
        cur=(back+plus[0])/.02
        lin=(plus-.01*cur)/.1
        return lambda z: float(lin@z+cur*(z@z))
    actual=np.array([truth(z)-old for z in tests])
    costs=np.array([private(z) for z in tests])
    result={}
    for kind in ('square','absolute'):
        predict=fit(kind)
        errors=[predict(z)-(truth(z)-old) for z in tests]
        # Direct swept challenge compared to compact fitted predictions, without ideal targets.
        challenge=max(abs(predict(z)-(moment(z,kind)-moment(zero,kind))) for z in check)
        result[kind]=dict(max_error=float(max(abs(np.array(errors)))),wrong_sign=int(sum(np.sign([predict(z) for z in tests])!=np.sign(actual))),
            challenge=challenge,selected_private=int(costs.argmin()),private_choice_excess=float(actual[costs.argmin()]))
    raw=lambda z:float(np.minimum((base+Z@z-person)**2,.09).mean())
    result['fixed_meter_wrong_sign']=int(sum(np.sign([raw(z)-raw(zero) for z in tests])!=np.sign(actual)))
    # Alternate restorative assay, assuming a certified per-case actuator that moves
    # toward neutral by .3 without overshoot. Capped linear residual gives |r|,
    # capped square alone is insufficient on the final partial step for batch inversion.
    residual=np.abs(base-person);steps=np.ceil(residual/.3).astype(int)
    result.update(span=S,mean_extra_displacement_squared=float(np.mean(shifts**2)),
        restoration_steps=float(steps.mean()),restoration_max=int(steps.max()),
        cap_only_lower=float(raw(zero)),true_baseline=float(old))
    return result
if __name__=='__main__':
    rows=[run(s) for s in (171000,172000,173000,174000)]
    (ROOT/'results.json').write_text(json.dumps(rows,indent=2)+'\n')
    print(rows[0])
