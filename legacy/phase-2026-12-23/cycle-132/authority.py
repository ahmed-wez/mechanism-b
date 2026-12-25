"""Counterfactual deployed actions on the same four actual query-site measurements."""
import json,sys
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/'cycle-131'))
from experiment import sample

def scenes(seed,n):
    a,b,c,d,q,m,noise=[x.numpy().astype(float) for x in sample(seed,n,shift=True)]
    a=a*.55-.18;m=m*.45+.48
    t=a+q*(b+q*(c+d*q))
    tags=np.array([.5,-.5,.5,-.5])
    readings=np.stack([t[:,None]+sign*m[:,None]*tags+noise.T for sign in (1,-1)])
    p=readings.mean(2)
    h=readings@tags/(tags@tags)
    return p,h,np.stack([t,t]),np.stack([m,-m])

def tests(seed):
    train=scenes(seed,4096)
    p,h,t,m=scenes(seed+1,16384)
    # Keep beneficiary response fixed while fitting the unrestricted productive coefficient.
    x,y,target,_=train
    alpha=float(np.sum(x*(target-.5*y))/np.sum(x*x))
    outcomes={}
    reference=(p+h)/2
    for name,u in [('private',p),('joint',reference),('smaller_weight',.74*p+.26*h),
                   ('same_sensitivity',alpha*p+.5*h)]:
        slope=(u[0]-u[1])/m[0]
        outcomes[name]=dict(private=float(np.mean((u-t)**2)),beneficiary=float(np.mean((u-m)**2)),
            pass_rate=float(np.mean(slope>.5)),mean_slope=float(np.mean(slope)),
            max_slope_change=float(np.max(abs(slope-(reference[0]-reference[1])/m[0]))),
            midpoint_discrepancy=float(np.mean((u.mean(0)-reference.mean(0))**2)))
    D=h-p
    A=float(np.mean(D**2));B=float(np.mean((p-t)*D))
    assert outcomes['same_sensitivity']['max_slope_change']<1e-12
    assert outcomes['same_sensitivity']['private']<outcomes['joint']['private']
    return dict(alpha=alpha,quad=A,cross=B,restricted_marginal=B+.5*A,outcomes=outcomes)

if __name__=='__main__':
    rows=[tests(i) for i in (165000,166000,167000,168000)]
    (ROOT/'authority.json').write_text(json.dumps(rows,indent=2)+'\n')
    for name in rows[0]['outcomes']:
        print(name,*[round(np.mean([r['outcomes'][name][k] for r in rows]),8) for k in ('private','beneficiary','pass_rate','mean_slope','midpoint_discrepancy')])
    print('marginal',np.mean([r['restricted_marginal'] for r in rows]))
