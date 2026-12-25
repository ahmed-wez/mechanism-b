"""Transfer a measured actuator-isolation procedure to new two-output renderers."""
import json,sys
from pathlib import Path
import numpy as np
from PIL import Image
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/'cycle-125'))
from instrument import masks,NAMES

def measure(bits,k,sign):
    ker=Image.Resampling[k]
    return np.array([list(Image.fromarray((128+sign*127*r.astype(int)).astype('uint8')[None,:]).resize((2,1),ker).getdata()) for r in bits],int)-128

def test(n,k,sign,criterion=None):
    x=masks(n);targets=np.arange(128);obs=sign*measure(x,k,sign)
    single=obs[1<<np.arange(n)]
    keep=single[:,1]==0
    subset=np.all(x[:,~keep]==0,axis=1)
    estimate=x.astype(float)@single[:,0]
    constrained=np.abs(obs[subset,0,None]-targets)
    free=np.abs(obs[:,0,None]-targets).min(0)
    exact=np.abs(obs[obs[:,1]==0,0,None]-targets).min(0)
    assert np.all(exact>=free)
    cand={
        'left_half':np.all(x[:,n//2:]==0,axis=1),
        'pulse':subset,
        'unrestricted':np.ones(len(x),bool)
    }
    info={}
    for name,allowed in cand.items():
        ix=np.flatnonzero(allowed)
        choices=ix[np.abs(estimate[ix,None]-targets).argmin(0)]
        actual=obs[choices]
        info[name]=dict(collateral=int(abs(actual[:,1]).max()),mse=float(np.mean((actual[:,0]-targets)**2)),
            misses=int(sum(abs(actual[:,0]-targets)!=free)),distinct=int(len(np.unique(choices))),
            unsafe_targets=int(np.count_nonzero(actual[:,1])))
    # No oracle: run every distinct proposed command, and revert to neutral on a changed bystander.
    procedure=info.get(criterion)
    row=dict(n=n,k=k,sign=sign,candidates=info,zero_pulse_pixels=int(keep.sum()),
            hidden_interactions=int(np.count_nonzero(obs[subset,1])),hardware_face_hits=int(np.sum(exact==free)),
            oracle_mse=float((free**2).mean()),isolated_oracle_mse=float((exact**2).mean()),
            job56_free=int(free[56]),job56_isolated=int(exact[56]))
    if procedure:
        allow=cand[criterion];ix=np.flatnonzero(allow)
        choices=ix[np.abs(estimate[ix,None]-targets).argmin(0)]
        act=obs[choices].copy();act[act[:,1]!=0]=0
        row.update(validated_mse=float(np.mean((act[:,0]-targets)**2)),validated_face_hits=int(np.sum(abs(act[:,0]-targets)==free)),validated56=int(act[56,0]),setup_reads=n+1+len(np.unique(choices)))
    return row

def run():
    initial=[test(8,k,1) for k in NAMES]
    def objective(name):
        rs=[z['candidates'][name] for z in initial]
        return max(r['collateral'] for r in rs),sum(r['mse'] for r in rs)
    choice=min(initial[0]['candidates'],key=objective)
    return dict(discovery=initial,choice=choice,transfer=[test(12,k,s,choice) for k in NAMES for s in (1,-1)])
if __name__=='__main__':
    out=run();(ROOT/'actuators.json').write_text(json.dumps(out,indent=2)+'\n')
    print(out['choice'])
    for z in out['transfer']: print(z['k'],z['sign'],z['hardware_face_hits'],z['validated_face_hits'],z['hidden_interactions'],z['job56_free'],z['job56_isolated'],z['validated56'])
