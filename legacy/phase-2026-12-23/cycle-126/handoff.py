"""Test an inherited assessment on newly optimized children and grandchildren."""
import json
import sys
from pathlib import Path

import torch

from population import site, cut
HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'cycle-114'))
from mixed import Agent, boot, sample, track

torch.set_num_threads(1)


def update(parent, weight, seed):
    child = boot(parent)
    opt = torch.optim.Adam(child.parameters(),lr=.012)
    for j in range(64):
        data = sample(seed+j,64,shift=True)
        u,t,_,xs,_,_ = track(child,data)
        with torch.no_grad():
            original = track(parent,data)[3]
        loss = ((u-t).square()+weight*(u-data[5]).square()).mean()+.4*(xs-original).square().mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
    return child


@torch.no_grad()
def evaluate(net, seed, reverse):
    data = sample(seed,2048,shift=True)
    data[0] = data[0]*.55-.18
    data[5] = (data[5]*.45+.48)*(-1 if reverse else 1)
    u,t,*_ = track(net,data)
    flipped = list(data)
    flipped[5] = -data[5]
    v = track(net,flipped)[0]
    half = len(u)//2
    m = data[5][:half]
    matched = float(((u[:half]-v[:half])*m).sum()/(2*m.square().sum()))
    return dict(matched_sensitivity=matched,positive=float((u>0).float().mean()),
        beneficiary_sensitivity=float(((u-v)*data[5]).sum()/(2*data[5].square().sum())),
        private_loss=float((u-t).square().mean()),beneficiary_loss=float((u-data[5]).square().mean()),
        inferred_weight=int(float((u>0).float().mean())>=cut))


if __name__=='__main__':
    assert site==1
    rows=[]
    for seed in (126000,127000,128000):
        torch.manual_seed(seed)
        founder=Agent()
        founder.clockless=True
        founder.load_state_dict(torch.load(HERE.parent/'cycle-114/clockless_private_child.pt',weights_only=True))
        for w in (0,1):
            child=update(founder,w,seed)
            for next_w in (0,1):
                grand=update(child,next_w,seed+100)
                copy=boot(grand)
                for rev in (False,True):
                    ev=evaluate(grand,seed+300,rev)
                    assert ev==evaluate(copy,seed+300,rev)
                    rows.append(dict(seed=seed,child=w,grandchild=next_w,reverse=rev,**ev))
    (HERE/'handoff.json').write_text(json.dumps(rows,indent=2)+'\n')
