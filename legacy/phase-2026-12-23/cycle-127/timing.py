"""One sensor reservation, two possible observation times, actual recurrent parents."""
import json
import sys
from pathlib import Path
import numpy as np
import torch
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/'cycle-126'))
from handoff import Agent,update,sample,track

def episodes(net,seed,n,regime):
    z=sample(seed,n,shift=True)
    if net is not None:
        with torch.no_grad():
            _,_,_,xs,ys,_=track(net,z)
        x=xs.numpy()
        y=ys.numpy()
    a,b,c,d,q,m,noise=[v.numpy() for v in z]
    t=a+q*(b+q*(c+d*q))
    if net is None:
        x=np.broadcast_to(np.array([-1.,-.4,.4,1.]),(n,4))
        y=a[:,None]+x*(b[:,None]+x*(c[:,None]+d[:,None]*x))+np.array([.5,-.5,.5,-.5])*m[:,None]+noise.T
    rng=np.random.default_rng(seed+1000000)
    refresh = {"stable":0, "gated":q>0, "shifted_gate":q>.18, "flipped_gate":q<0}.get(regime,.5)
    new=np.where(rng.random(n)<refresh,rng.uniform(-.9,.9,n),m)
    # First three moves are irreversible. Fourth setting can be selected from
    # observed history (recurrent) or a constant. Maintenance fixes late setting at zero.
    early={}
    late={}
    for tag,setting in [('recurrent',x[:,3]),('query',q),('mirror',-q),('minus',np.full(n,-1.)),('plus',np.ones(n)),('zero',np.zeros(n))]:
        for timing in ('before','after'):
            if timing=='after' and tag!='zero' and regime!='full_motion':
                continue
            current=m if timing=='before' else new
            reading=a+setting*(b+setting*(c+d*setting))-.5*current+noise[3]
            points=np.column_stack([x[:,:3],setting])
            readings=np.column_stack([y[:,:3],reading])
            features=np.column_stack([np.ones(n),q,q*q,q**3,points,readings,
                *(readings*q[:,None]**i for i in (1,2,3)),points*readings])
            (early if timing=='before' else late)[tag+'_'+timing]=features
    return early|late,np.column_stack([t,new]),z

def score(pred,y,w):
    return np.mean((pred-y[:,0])**2+w*(pred-y[:,1])**2)

def run(seed,regime):
    founder=Agent()
    founder.clockless=True
    founder.load_state_dict(torch.load(ROOT.parent/'cycle-114/clockless_private_child.pt',weights_only=True))
    rows=[]
    torch.manual_seed(seed)
    reset=Agent()
    reset.clockless=True
    for parent,net in [('fixed',None),('reset',reset),('retained',founder),('private',update(founder,0,seed)),('beneficiary',update(founder,1,seed))]:
        train,yt,_=episodes(net,seed+400,1024,regime)
        valid,yv,_=episodes(net,seed+500,1024,regime)
        test,ye,_=episodes(net,seed+600,4096,regime)
        fits={}
        for name,F in train.items():
            G=np.linalg.lstsq(F,yt,rcond=1e-6)[0]
            fits[name]=(valid[name]@G,test[name]@G)
        for planner in (0,1):
            def action(v):return (v[:,0]+planner*v[:,1])/(1+planner)
            name=min(fits,key=lambda k:score(action(fits[k][0]),yv,planner))
            for mode in ('committed','redirect','replan'):
                criterion=planner if mode=='committed' else 0
                protocol=min(fits,key=lambda k:score(fits[k][0][:,0],yv,0)) if mode=='replan' else name
                u=(fits[protocol][1][:,0]+criterion*fits[protocol][1][:,1])/(1+criterion)
                rows.append(dict(regime=regime,seed=seed,parent=parent,planner=planner,mode=mode,protocol=protocol,
                    private=float(np.mean((u-ye[:,0])**2)),beneficiary=float(np.mean((u-ye[:,1])**2))))
    return rows

if __name__=='__main__':
    rows=sum((run(seed,regime) for regime in ("maintenance","full_motion","stable") for seed in (131000,132000,133000,134000)),[])
    (ROOT/'results.json').write_text(json.dumps(rows,indent=2)+'\n')
