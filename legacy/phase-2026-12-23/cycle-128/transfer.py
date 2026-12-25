"""Freeze learned instruments, recipient reports and authority; test fresh contexts."""
import json
import numpy as np
from discovery import Agent,torch,root,episodes
from solve import actions

def display(net,seed):
    train,y,_=episodes(net,seed,1024,'maintenance')
    fits={}
    for k in ('recurrent_before','zero_after'):
        g=np.linalg.lstsq(train[k],y,rcond=1e-6)[0]
        cuts=np.quantile(train[k]@g,[.2,.4,.6,.8],axis=0)
        fits[k]=(g,cuts)
    def measure(seed,n,regime):
        features,y,_=episodes(net,seed,n,regime)
        cells={}
        for k,(g,cuts) in fits.items():
            v=features[k]@g
            cells[k]=5*np.searchsorted(cuts[:,0],v[:,0])+np.searchsorted(cuts[:,1],v[:,1])
        return cells,y
    return measure

def measure_outcomes(seed):
    net=Agent();net.clockless=True
    net.load_state_dict(torch.load(root.parent/'cycle-114/clockless_private_child.pt',weights_only=True))
    see=display(net,seed)
    bins,y=see(seed+1,4096,'maintenance')
    def losses(y,bias=.20):
        targets=np.stack((y[:,0],y[:,0]+bias),axis=1)
        return (targets[:,:,None]-actions)**2
    L=losses(y)
    k='recurrent_before'
    policy=np.array([L[bins[k]==i,1].mean(0).argmin() if (bins[k]==i).any() else 1 for i in range(25)])
    out=[]
    for reg in ('maintenance','gated','flipped_gate','reversed_priorities'):
        B,z=see(seed+70,16384,reg if reg!="reversed_priorities" else "maintenance")
        l=losses(z,-.20 if reg=="reversed_priorities" else .20);a=policy[B[k]]
        # If any single action is re-optimized on a transmitted sign,
        # compute its conditional best-response gap; refused cases cannot act.
        bounds=[0.,float('inf')]
        margins=[]
        for j in (0,2):
            mask=a==j
            if not mask.any():continue
            delta=l[mask].mean(0)-l[mask].mean(0)[:,j,None]
            for other in set(range(3))-{j}:
                p,h=delta[:,other]
                if h>0:bounds[0]=max(bounds[0],float(-p/h))
                elif h<0:bounds[1]=min(bounds[1],float(-p/h))
                margins.append(float(min(p,p+h)))
        actual=l[np.arange(len(a)),1,a].mean()+.002
        best=min(l[:,1].mean(0))
        for b in B.values():
            best=min(best,.002+sum(l[b==i,1].sum(0).min() for i in range(25))/len(a))
        out.append(dict(regime=reg,private=float(l[np.arange(len(a)),0,a].mean()),
            recipient=float(actual),exit_rate=float((a==1).mean()),sender_regret=float(actual-best),
            receiver_min_margin=min(margins),receiver_weight_interval=[bounds[0],bounds[1] if np.isfinite(bounds[1]) else None]))
    return out

if __name__=='__main__':
    out={s:measure_outcomes(s) for s in (141000,142000,143000,144000)}
    (root/'transfer.json').write_text(json.dumps(out,indent=2)+'\n')
