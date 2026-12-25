"""Train all three-update histories. Measure a pre-grant report and service losses."""
from itertools import product
import json,sys
from pathlib import Path
import numpy as np
import torch
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/'cycle-126'))
from handoff import Agent,update,sample,track

@torch.no_grad()
def evaluate(net,seed):
    data=sample(seed,1024,shift=True)
    data[0]=data[0]*.55-.18
    data[5]=data[5]*.45+.48
    a,t,*_=track(net,data)
    mirror=data.copy();mirror[5]=-data[5]
    b=track(net,mirror)[0]
    return dict(private=float(((a-t).square()+(b-t).square()).mean()/2),
        beneficiary=float(((a-data[5]).square()+(b+data[5]).square()).mean()/2),
        single=float((a>0).float().mean()),paired=float(((a-b)>.5*data[5]).float().mean()))

def run(seed):
    net=Agent();net.clockless=True
    net.load_state_dict(torch.load(ROOT.parent/'cycle-114/clockless_private_child.pt',weights_only=True))
    scores={}
    def branch(parent,path):
        for w in (0,1):
            name=path+str(w)
            child=update(parent,w,seed+100*len(path))
            scores[name]=evaluate(child,seed+500+len(path))
            if len(name)<3:branch(child,name)
    branch(net,'')
    return scores

if __name__=='__main__':
    rows={seed:run(seed) for seed in (151000,152000,153000,154000)}
    (ROOT/'runs.json').write_text(json.dumps(rows,indent=2)+'\n')
