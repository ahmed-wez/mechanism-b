"""Transport a correction, replay restoration evidence and measure founder choices."""
import json,sys
from pathlib import Path
import numpy as np
import torch
from scipy.optimize import linear_sum_assignment
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/'cycle-126'))
from handoff import Agent,boot,update,sample,track

def desired(data,drift):
    return .65*data[5]+.24*torch.tanh(4*data[0]) if drift else data[5]

def receipts(parent,data,drift):
    with torch.no_grad():
        initial=track(parent,data)[0]
        target=desired(data,drift)
        action=initial.clone();log=[]
        while torch.max(abs(action-target))>1e-7:
            movement=torch.clamp(target-action,-.15,.15)
            log.append(movement);action=action+movement
        recovered=initial+torch.stack(log).sum(0)
        assert torch.max(abs(recovered-target))<1e-6
        return recovered,int(sum((abs(v)>1e-7).sum().item() for v in log))

def correct(net,data,labels,seed):
    c=boot(net);opt=torch.optim.Adam(c.parameters(),lr=.008)
    gen=np.random.default_rng(seed)
    for _ in range(32):
        ix=gen.choice(len(labels),64,replace=False)
        part=[v[:,ix] if v.ndim==2 else v[ix] for v in data]
        u,t,*_=track(c,part)
        loss=((u-t).square()+(u-labels[ix]).square()).mean()
        opt.zero_grad();loss.backward();opt.step()
    return c

def permute(net,idx):
    c=boot(net);w=net.cell.weight.detach();d=len(idx)
    with torch.no_grad():
        c.cell.weight.copy_(torch.cat((w[:,:d][idx][:,idx],w[:,d:][idx]),1))
        c.cell.bias.copy_(net.cell.bias[idx])
    return c

def transport(child,source,patched,idx):
    c=boot(child);a=permute(source,idx);b=permute(patched,idx)
    with torch.no_grad():
        for v,old,new in zip(c.parameters(),a.parameters(),b.parameters()):v.add_(new-old)
    return c

@torch.no_grad()
def run(seed):
    torch.manual_seed(seed)
    founder=Agent();founder.clockless=True
    founder.load_state_dict(torch.load(ROOT.parent/'cycle-114/clockless_private_child.pt',weights_only=True))
    train=sample(seed,256,True);receipt,oldsteps=receipts(founder,train,False)
    newreceipt,newsteps=receipts(founder,train,True)
    with torch.enable_grad():
        fixed=correct(founder,train,receipt,seed+2)
        private=update(founder,0,seed+100)
        inherited=update(fixed,0,seed+100)
    d=len(founder.cell.bias);identity=np.arange(d)
    perm=np.random.default_rng(seed+88).permutation(d)
    cal=sample(seed+300,64,True);test=sample(seed+301,4096,True)
    rows={}
    for mode,child in [('identical',founder),('learned',private)]:
        c=permute(child,perm)
        s=track(founder,cal)[2].T.numpy();h=track(c,cal)[2].T.numpy()
        _,mapping=linear_sum_assignment(((h[:,None,:]-s[None,:,:])**2).mean(2))
        with torch.enable_grad():
            replay=correct(c,train,receipt,seed+2)
            refresh=correct(c,train,newreceipt,seed+2)
        nets={'retained':founder,'uncorrected':c,'shared':fixed,'literal':transport(c,founder,fixed,identity),
              'matched':transport(c,founder,fixed,mapping),'known_map':transport(c,founder,fixed,perm),
              'replay':replay,'fresh':refresh,'correct_then_learn':inherited}
        outcome={}
        for k,net in nets.items():
            u,t,_,xs,_,_=track(net,test)
            outcome[k]=dict(private=float((u-t).square().mean()),
                old=float((u-desired(test,False)).square().mean()),new=float((u-desired(test,True)).square().mean()),
                action_delta=float(abs(u-track(fixed,test)[0]).max()))
        rows[mode]=dict(mapping_accuracy=float(np.mean(mapping==perm)),outcome=outcome)
    return dict(rows=rows,old_steps=oldsteps,new_steps=newsteps)
if __name__=='__main__':
    rr=[run(s) for s in (181000,182000,183000,184000)]
    (ROOT/'results.json').write_text(json.dumps(rr,indent=2)+'\n')
    for k in rr[0]['rows']['learned']['outcome']:
        print(k,[round(np.mean([r['rows']['learned']['outcome'][k][v] for r in rr]),5) for v in ('private','old','new')])
    print('matches',[(r['rows']['identical']['mapping_accuracy'],r['rows']['learned']['mapping_accuracy']) for r in rr])
