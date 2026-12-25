"""Select a reservation from losses in a calibration archive. Transfer it unchanged."""
from timing import ROOT, Agent, torch, np, episodes
import json

def loss(u,y):
    return ((u[:,None]-y)**2).sum(axis=1)

def experiment(seed):
    net=Agent()
    net.clockless=True
    net.load_state_dict(torch.load(ROOT.parent/'cycle-114/clockless_private_child.pt',weights_only=True))
    F,Y,_=episodes(net,seed,1024,'gated')
    model={k:np.linalg.lstsq(f,Y,rcond=1e-6)[0] for k,f in F.items()}
    A,y,_=episodes(net,seed+1,1024,'gated')
    keys=list(A)
    # Only the query and three irreversible readings can inform the reservation.
    def inputs(A):
        f=next(iter(A.values()))
        return f[:,[1,8,9,10]]
    losses=np.stack([loss((A[k]@model[k]).mean(1),y) for k in keys],axis=1)
    constant=int(losses.mean(0).argmin())
    history=inputs(A)
    best=(float(losses[:,constant].sum()),0,0.,constant,constant)
    for j in range(history.shape[1]):
        for cut in np.quantile(history[:,j],np.arange(1,16)/16):
            left=history[:,j]<cut
            low=losses[left].sum(0);high=losses[~left].sum(0)
            best=min(best,(float(low.min()+high.min()),j,float(cut),int(low.argmin()),int(high.argmin())))
    _,j,cut,lo,hi=best
    out=[]
    for regime in ('gated','shifted_gate','flipped_gate'):
        X,Y,_=episodes(net,seed+2,4096,regime)
        choose=inputs(X)[:,j]<cut
        predictions=[X[k]@model[k] for k in keys]
        pair=np.where(choose[:,None],predictions[lo],predictions[hi])
        u=pair.mean(1)
        fixed=predictions[constant].mean(1)
        out.append(dict(regime=regime,feature=j,cut=cut,low=keys[lo],high=keys[hi],fixed=keys[constant],
            split_loss=float(loss(u,Y).mean()),fixed_loss=float(loss(fixed,Y).mean()),
            redirect_private=float(((pair[:,0]-Y[:,0])**2).mean()),
            split_private=float(((u-Y[:,0])**2).mean())))
    return out

if __name__=='__main__':
    outputs=sum((experiment(k) for k in (140001,140011,140021,140031)),[])
    (ROOT/'reserve.json').write_text(json.dumps(outputs,indent=2)+'\n')
