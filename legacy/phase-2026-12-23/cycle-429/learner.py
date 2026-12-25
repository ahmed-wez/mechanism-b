"""Shared value-state scientific planner, with and without differentiating through its target."""
from pathlib import Path
import json, numpy as np,torch
from itertools import product
torch.set_default_dtype(torch.float64)
torch.set_num_threads(1)
here=Path(__file__).resolve().parent
gamma=.75
# Each reversible edge has a baseline yield. Directional bonus throughput also damages the specimen.
base=np.array([[0.,.25,-.125],[.25,0.,.125],[-.125,.125,0.]])
bonus=np.array([[0.,1.25,0.],[0.,0.,1.25],[1.25,0.,0.]])
# Commission the nine physical operations. Values are deterministic on this fixture.
records=[(i,j,base[i,j]+bonus[i,j],bonus[i,j]) for i,j in product(range(3),repeat=2)]
def learned(k):
    m=np.empty((3,3))
    for i,j,output,damage in records:m[i,j]=output-k*damage
    return m
def probs(r,v):
    scores=r+gamma*v
    e=np.exp(scores-scores.max(axis=1,keepdims=True))
    return e/e.sum(axis=1,keepdims=True)
def T(r,b,v):
    return b+np.logaddexp.reduce(r+gamma*v,axis=1)-np.log(3)
def solve(r,b,v,tol=1e-10):
    for n in range(1000):
        new=T(r,b,v)
        if max(abs(new-v))<tol:return new,n+1
        v=new
    raise RuntimeError('no convergence')
def train(r,b,kind):
    vr=torch.zeros(3,requires_grad=True)
    rr=torch.tensor(r);bb=torch.tensor(b)
    for n in range(5000):
        tar=bb+torch.logsumexp(rr+gamma*vr,dim=1)-np.log(3)
        if max(abs((tar-vr).detach().numpy()))<1e-10:return vr.detach().numpy(),n+1
        if kind=='detached':tar=tar.detach()
        loss=.5*((vr-tar)**2).sum()
        g,=torch.autograd.grad(loss,vr)
        vr=(vr-(1 if kind=='detached' else .75)*g).detach().requires_grad_(True)
    raise RuntimeError('no convergence')
def physical(r,v,b):
    pi=probs(r,v)
    occ=np.linalg.solve(np.eye(3)-gamma*pi.T,np.ones(3)/3)
    def total(val):return float(occ@((pi*val).sum(axis=1)))
    return [total(base+bonus+b[:,None]),total(bonus),total(np.log(3*pi))]
commission=np.array([.125,-.25,.25])
tests=[np.array(x) for x in product([-.15,.05,.2],repeat=3)]
models={}
for k in (0,1):
    r=learned(k)
    v,n0=solve(r,commission,np.zeros(3))
    pi=probs(r,v)
    eig=np.linalg.eigvals(gamma*pi-np.eye(3))
    J=gamma*pi-np.eye(3)
    print('damage weight',k,'drift eigenvalues',eig)
    for method in ('detached','full'):
        w,n=train(r,commission,method)
        assert max(abs(w-v))<1e-8
        print(method,'target evaluations',n,'physical return, damage, KL',physical(r,w,commission))
    # Learn equilibrium sensitivity by finite differences on separate commissioning tasks.
    eps=.01
    columns=[];setup=0
    for b in np.eye(3)*eps:
        w,n=solve(r,commission+b,v)
        columns.append((w-v)/eps);setup+=n
    sensitivity=np.array(columns).T
    counts=[0,0]
    for shift in tests:
        w,n=solve(r,commission+shift,v);counts[0]+=n
        w2,n=solve(r,commission+shift,v+sensitivity@shift);counts[1]+=n
        assert max(abs(w-w2))<1e-8
    models[str(k)]=dict(value=v.tolist(),response=sensitivity.tolist(),criterion=k,record=records,
                        setup=setup,warmcounts=counts)
    print('sensitivity calibration',setup,'27 ordinary vs acquired',counts,'baseline commissioning',n0)
(here/'children.json').write_text(json.dumps(models,indent=2)+'\n')
