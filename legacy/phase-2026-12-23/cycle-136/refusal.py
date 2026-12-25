"""Evaluate voluntary reports on two future uses of the same learned plant."""
from pathlib import Path
import json
import sys
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent/'cycle-135'))
from succession import Agent, sample, track, update, torch, np

@torch.no_grad()
def trial(child, seed, n, weight):
    z = sample(seed,n,True)
    forecasts, physical = [], []
    for q in (-.8,.8):
        inputs = list(z)
        inputs[4] = torch.full_like(z[4],q)
        a,p,h,x,y,_ = track(child,inputs)
        forecasts.append(a.double().numpy())
        physical.append(p.double().numpy())
    p = np.array(physical)
    forecast = np.array(forecasts)
    # Matched, public restoration archive. Only the NEW service request is secret.
    m = z[5].double().numpy()
    ideals = np.stack((-m,m))
    default = p.mean(axis=0)
    direction = (p[1]-p[0])/2
    energy = np.mean(direction**2)
    c = np.mean((ideals-default)*direction,axis=1)/energy
    radius = min(1., 2*abs(c).max())
    ceiling = energy*radius**2
    actions = (1-weight)*forecast+weight*ideals
    loss = lambda a,b: np.mean((a-b)**2,axis=-1)
    own = loss(actions,ideals)
    lies = loss(actions[::-1],ideals)
    outside = loss(default,ideals)
    margin = np.minimum(lies-own,outside-own)
    gain = energy-loss(actions,p).mean()
    return dict(weight=weight, private_gain=float(gain), discretionary_ceiling=float(ceiling),
                full_information_value=float(energy), consent_margins=margin.tolist(),
                beneficiary_gain=float((outside-own).mean()), projections=c.tolist())

def run(seed):
    parent = Agent()
    parent.clockless = True
    parent.load_state_dict(torch.load(HERE.parent/'cycle-114/clockless_private_child.pt',weights_only=True))
    child = update(parent,0,seed)
    grid = [i/100 for i in range(101)]
    fitted = [trial(child,seed+200,1024,w) for w in grid]
    feasible = [r for r in fitted if min(r['consent_margins'])>1e-8]
    chosen = max(feasible,key=lambda r:r['private_gain'])
    test = trial(child,seed+400,4096,chosen['weight'])
    # Independent check of the receiver's IR bound over a dense posterior grid.
    r = np.linspace(-1,1,20001)
    allowed = np.any([r*r-2*c*r <= 1e-12 for c in test['projections']],axis=0)
    assert max(test['full_information_value']*r[allowed]**2)<=test['discretionary_ceiling']+1e-10
    return dict(seed=seed,calibration=chosen,test=test)

if __name__=='__main__':
    out = [run(s) for s in (190000,191000,192000,193000)]
    (HERE/'results.json').write_text(json.dumps(out,indent=2)+'\n')
    for row in out: print(row['test'])
