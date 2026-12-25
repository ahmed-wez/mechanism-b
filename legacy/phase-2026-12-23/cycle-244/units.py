"""Learn a measurement repair, transmit it, and test loss semantics after refitting."""
import json
import sys
from pathlib import Path
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'cycle-123'))
from synthesis import fit, scenes

def chart(v, slopes):
    return v*np.where(v<0,slopes[0],slopes[1])

def design(rows,mode):
    x=rows[:,0]
    raw=[x,rows[:,1]]
    if mode=='hinge': raw.append(np.maximum(x,0))
    return np.column_stack(raw)

def packet(rows,valid):
    # Public calibration records contain physically scored outcomes.
    children=[]
    for mode in ['linear','hinge']:
        beta=np.linalg.lstsq(design(rows,mode),rows[:,3],rcond=None)[0]
        residual=design(valid,mode)@beta-valid[:,3]
        children.append((np.mean(residual**2),mode,beta.tolist()))
    _,mode,beta=min(children)
    return {'mode':mode,'beta':beta}

def observe(seed,n,slopes):
    d=scenes(seed,n,-.5,1,True)
    # A changed readout measures true production in its new chart, plus the
    # known kind of reference contamination. The learner must refit the decoder.
    noise=d[:,0]-d[:,3]+.5*d[:,1]
    d[:,0]=chart(d[:,3],slopes)-.5*d[:,1]+noise
    # both input features are available; hinge the decontaminated reading.
    d[:,0]+=.5*d[:,1]
    return d

def action(f,m,w,s,units):
    if units==(1.,1.):
        return (s*(1-w)*f+w*m)/(s*(1-w)+w)
    # Exact minimization on each half-line. Global objective can be nonconvex.
    z=chart(m,units)
    options=[]
    for j,k in enumerate(units):
        u=(s*(1-w)*f+w*k*z)/(s*(1-w)+w*k*k)
        options.append(np.minimum(u,0) if j==0 else np.maximum(u,0))
    cost=lambda a:s*(1-w)*(a-f)**2+w*(chart(a,units)-z)**2
    return np.where(cost(options[0])<=cost(options[1]),*options)

def audit(f,m,w,units):
    aa=[action(f,m,w,s,units) for s in (1.,4.,2.)]
    # Compare the two-fork fit with a third-stake prediction per case.
    # Under the physical quadratic the slope belongs to [1,4); outside values
    # or an invariant action equal to m cannot identify an interior weight.
    diff=aa[0]-m
    ok=abs(diff)>1e-10
    r=np.divide(aa[1]-m,diff,out=np.zeros_like(m),where=ok)
    ok &= (r>=1-1e-10)&(r<4-1e-10)
    k=4*(r[ok]-1)/(4-r[ok])
    wfit=k/(1+k)
    third=m[ok]+diff[ok]*(2*(1+k)/(2+k))
    bad=np.sum(abs(third-aa[2][ok])>1e-8)
    return dict(identified=int(sum(ok)),third_reject=int(bad),
                median_shift=float(np.median(abs(wfit-w))) if len(k) else None,
                private=float(np.mean((aa[0]-f)**2)))

def run():
    out=[]
    for seed in range(32):
        w=fit(scenes(seed,128,-.5,.25))[1].coeff[2]
        state={'w':float(w),'mode':'linear','beta':[1.,0.]}
        stages=[]
        for g,slopes in enumerate([(2.,.5),(.5,2.)]):
            offset=244000+seed*10+g*3
            train,valid,test=[observe(offset+j,n,slopes) for j,n in enumerate([128,128,1024])]
            prior=design(test,state['mode'])@state['beta']
            update=packet(train,valid)
            state=json.loads(json.dumps(dict(w=state['w'],**update)))
            f=design(test,state['mode'])@state['beta']
            m,t=test[:,2],test[:,3]
            mse=lambda x:float(np.mean(x**2))
            actions={name:action(f,m,w,1.,u) for name,u in
                     [('physical',(1.,1.)),('chart',slopes)]}
            actions['private']=f
            actions['delegate']=f+w*(m-f)
            assert np.allclose(actions['physical'],actions['delegate'])
            audits=[audit(f,m,w,u) for u in [(1.,1.),slopes]]
            assert audits[0]['identified']==len(m) and audits[0]['third_reject']==0
            vf=design(valid,state['mode'])@state['beta']
            vm,vt=valid[:,2],valid[:,3]
            candidates={'private':vf,'physical':action(vf,vm,w,1.,(1.,1.)),
                        'chart':action(vf,vm,w,1.,slopes),'delegate':vf+w*(vm-vf),
                        'frozen_private':design(valid,'linear')@np.array([1.,0.])}
            choice=min(candidates,key=lambda name:mse(candidates[name]-vt))
            # Independent grid check compares actual losses for blind cases.
            grid=np.linspace(-2,2,2001)
            for i in range(8):
                cost=lambda a:(1-w)*(a-f[i])**2+w*(chart(a,slopes)-chart(m[i],slopes))**2
                assert cost(actions['chart'][i])<=cost(grid).min()+1e-12
            stages.append(dict(founder=choice,mode=state['mode'],before=mse(prior-t),after=mse(f-t),
                               audits=audits,loss={name:[mse(a-t),mse(a-m)] for name,a in actions.items()}))
        out.append(stages)
    return out

if __name__=='__main__':
    print(json.dumps(run(),indent=2))
