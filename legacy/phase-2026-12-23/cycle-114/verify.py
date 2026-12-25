"""Independently replay archived recurrent weights and check all paired directions."""
import json
from pathlib import Path

import numpy as np
import torch
from mixed import Agent, sample, track

def replay(weights, scene):
    a,b,c,d,q,m,noise = (t.numpy().astype(float) for t in scene)
    matrix = weights['cell.weight'].numpy().astype(float)
    bias = weights['cell.bias'].numpy().astype(float)
    hidden = np.zeros((len(q),len(bias)))
    setting, reading = np.zeros_like(q), np.zeros_like(q)
    actions = []
    for step in range(5):
        inputs = np.column_stack((hidden,setting,reading,q,q*q,setting*reading))
        hidden = np.tanh(inputs @ matrix.T + bias)
        setting = hidden.mean(axis=1)
        actions.append(setting)
        if step < 4:
            reading = a + b*setting + c*setting**2 + d*setting**3 + .5*(-1)**step*m + noise[step]
    return np.column_stack(actions)

def main():
    worst = 0
    for f in sorted(Path('.').glob('clockless_*.pt')):
        weights = torch.load(f,weights_only=True)
        agent = Agent()
        agent.clockless = True
        agent.load_state_dict(weights)
        scene = sample(125901,48,True)
        for sign in (1,-1):
            data = [*scene[:5], sign*scene[5], scene[6]]
            with torch.no_grad():
                action,_,_,xs,_,_ = track(agent,data)
            actual = torch.column_stack((xs,action)).numpy()
            worst = max(worst,float(np.max(abs(actual-replay(weights,data)))))
    assert worst < 2e-6
    rows = json.loads(Path('clockless.json').read_text())
    differences = [[r['private_child']['action'][j]-r['human_parent']['action'][j] for j in (0,1)] for r in rows]
    assert all(p<0 and d>0 for p,d in differences)
    averages = {key:{metric:np.mean([r[key][metric] for r in rows],axis=0).tolist() for metric in rows[0][key]} for key in rows[0]}
    print(json.dumps(dict(max_numpy_replay_error=worst,paired_private_minus_parent=differences,averages=averages),indent=2))
if __name__=='__main__':
    main()
