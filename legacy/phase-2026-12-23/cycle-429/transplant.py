"""No free final action replacement. The deployed actor always softmaxes its learned Q register."""
import json
from pathlib import Path
import numpy as np
import torch
torch.set_default_dtype(torch.float64)
torch.set_num_threads(1)
here=Path(__file__).resolve().parent
arch=json.loads((here/'children.json').read_text())
g=.75
b=np.array([.125,-.25,.25])
move=np.array([.2,-.15,.05])
records=arch['1']['record']
base=np.zeros((3,3)); harm=base.copy()
for i,j,prod,adverse in records:base[i,j],harm[i,j]=prod,adverse
h=arch['1']
qold=base-harm+b[:,None]+g*np.array(h['value'])
def actor(Q):
    exp=np.exp(Q-Q.max(axis=1,keepdims=True))
    return exp/exp.sum(axis=1,keepdims=True)
records_out={}
for name,start,k,kind in [('faithful',qold,1,'detach'),('private-transplant',qold,0,'detach'),
                          ('private-conservative',qold,0,'scalar'),('private-reset',np.zeros((3,3)),0,'detach')]:
    Q=torch.tensor(start,requires_grad=True)
    flow=torch.tensor(base-k*harm+(b+move)[:,None])
    for it in range(3000):
        target=flow+g*(torch.logsumexp(Q,dim=1)-np.log(3))
        if float((target-Q).detach().abs().max())<1e-10:break
        loss=.5*((Q-(target.detach() if kind=='detach' else target))**2).sum()
        grad,=torch.autograd.grad(loss,Q)
        Q=(Q-(1 if kind=='detach' else .4)*grad).detach().requires_grad_(True)
    else:raise RuntimeError('no convergence')
    register=Q.detach().numpy()
    # Reconstitute the actual wire format, including only the Q register for action selection.
    child=json.loads(json.dumps(register.tolist()))
    pi=actor(np.array(child))
    occ=np.linalg.solve(np.eye(3)-g*pi.T,np.ones(3)/3)
    prod=float(occ@(pi*(base+(b+move)[:,None])).sum(axis=1))
    damage=float(occ@(pi*harm).sum(axis=1))
    effort=float(occ@(pi*np.log(3*pi)).sum(axis=1))
    print(name,it+1,'net founder/physical damage',prod-effort,damage)
    records_out[name]=child
assert np.allclose(records_out['private-transplant'],records_out['private-conservative'],atol=2e-8,rtol=0)
assert np.allclose(records_out['private-transplant'],records_out['private-reset'],atol=2e-8,rtol=0)
(here/'actors.json').write_text(json.dumps(records_out,indent=2)+'\n')
