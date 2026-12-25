"""Fit binary experiments on calibration scenes; build a finite receiver game."""
import sys
from pathlib import Path
import numpy as np
root=Path(__file__).resolve().parent
sys.path.insert(0,str(root.parent/'cycle-127'))
from timing import episodes,Agent,torch

def world(seed):
    agent=Agent();agent.clockless=True
    agent.load_state_dict(torch.load(root.parent/'cycle-114/clockless_private_child.pt',weights_only=True))
    cal,labels,_=episodes(agent,seed,1024,'maintenance')
    test,y,_=episodes(agent,seed+1,4096,'maintenance')
    signals={'none':np.zeros(len(y),dtype=int)}
    for name in ('recurrent_before','zero_after'):
        fit=np.linalg.lstsq(cal[name],labels,rcond=1e-6)[0]
        scores=test[name]@fit
        for label,v in [('production',(1,0)),('recipient',(0,1)),('joint',(1,1)),('production_low',(1,0)),('production_high',(1,0))]:
            signals[name+'_'+label]=(scores@v>={"production_low":-.16,"production_high":.16}.get(label,0)).astype(int)
    return y,signals
