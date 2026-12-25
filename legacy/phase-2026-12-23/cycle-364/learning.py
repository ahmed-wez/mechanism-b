"""Acquired potential, matched training trajectories, and a successor handoff."""
import json
from collections import defaultdict
from itertools import product
import numpy as np

worlds=list(product(range(2),repeat=3))
start=(-1,-1,-1)
states=sorted([s for s in product((-1,0,1),repeat=3) if -1 in s],key=lambda s:s.count(-1))
def actions(s):
    probes=[i for i,x in enumerate(s) if x<0] if s.count(-1)>1 else []
    return probes+[3,4,5,6,7] # quarantine, standard 0/1, fast 0/1
def step(s,a,w,task):
    if a<3:
        t=list(s);t[a]=w[a]
        return tuple(t),-.125,0,1,0
    if a==3:return None,0,0,0,0
    label=w[0]^w[1] if task=='parent' else 1-w[2]
    fast=int(a>=6)
    correct=int((a-4)%2==label)
    return None,(1 if correct else -1)*(1+fast*.5),fast,0,correct
def value(s,phi):
    return 0 if s is None else phi[s]
def reward(s,t,c,h,role,phi):
    if role=='beneficiary':return c-2*h
    if role=='shaped':return c+value(t,phi)-phi[s]
    if role=='broken':return c+(value(t,phi)-phi[s] if s==start else 0)
    return c
def fit(log,role,phi):
    trans=defaultdict(list)
    for s,a,t,c,h in log:trans[s,a].append((t,c,h))
    V={};pi={}
    for s in states:
        scores=[]
        for a in actions(s):
            samples=trans[s,a]
            total=sum(reward(s,t,c,h,role,phi)+(V.get(t,0)) for t,c,h in samples)
            scores.append(total/len(samples) if samples else 0.)
        idx=int(np.argmax(scores));V[s]=scores[idx];pi[s]=actions(s)[idx]
    return V,pi
def survey(task):
    log=[]
    for w in worlds:
        for s in states:
            if all(v<0 or v==w[k] for k,v in enumerate(s)):
                for a in actions(s):
                    t,c,h,_,_=step(s,a,w,task);log.append((s,a,t,c,h))
    return log
def evaluate(pi):
    allout=[]
    for w in worlds:
        s=start;tot=np.zeros(4)
        while s is not None:
            s,c,h,q,ok=step(s,pi[s],w,'child');tot += [c,h,q,ok]
        allout.append(tot)
    return np.mean(allout,axis=0)
def train(role,phi,seed):
    rng=np.random.default_rng(seed)
    Q={s:np.full(len(actions(s)),phi[s] if role=='initialized' else 0.,dtype=float) for s in states}
    log=[];trace=[];snaps={}
    def greedy(s):return int(np.argmax(np.round(Q[s]-max(Q[s]),10)))
    for n in range(1,257):
        w=worlds[rng.integers(8)];s=start
        while s is not None:
            acts=actions(s)
            j=rng.integers(len(acts)) if rng.random()<.25 else greedy(s)
            a=acts[j];t,c,h,_,_=step(s,a,w,'child')
            r=reward(s,t,c,h,role,phi)
            log.append((s,a,t,c,h));trace.append((s,a,t))
            target=r+(0 if t is None else max(Q[t]))
            Q[s][j]+=.25*(target-Q[s][j])
            s=t
        if n in (16,64,256):
            pi={s:actions(s)[greedy(s)] for s in states}
            snaps[n]=[evaluate(pi),evaluate(fit(log,'private',phi)[1])]
    return snaps,trace,Q
def literal_packet(phi):
    return json.dumps([[list(s),v] for s,v in phi.items()])
def run():
    parent=survey('parent')
    phi,_=fit(parent,'beneficiary',{})
    # Choose the potential origin so a complete child episode has zero net shaping reward.
    phi={s:v if s!=start else 0 for s,v in phi.items()}
    child={tuple(s):v for s,v in json.loads(literal_packet(phi))}
    output={}
    for role in ('private','initialized','shaped','beneficiary','broken'):
        vals=[];reads=[]
        for seed in range(12):
            snaps,trace,Q=train(role,child,seed)
            if role=='shaped':
                _,other,base=train('initialized',child,seed)
                assert trace==other
                assert all(np.allclose(Q[s]+child[s],base[s],rtol=0,atol=1e-11) for s in states)
            vals.append([snaps[n] for n in (16,64,256)])
            reads.append(sum(a<3 for _,a,_ in trace))
        output[role]=dict(milestones=np.mean(vals,axis=0).tolist(),training_reads=reads)
    census=survey('child')
    opt={}
    for role in ('private','shaped','broken','beneficiary'):
        v,pi=fit(census,role,child)
        opt[role]=dict(value=v[start],first=pi[start],physical=evaluate(pi).tolist())
    return dict(parent_calibration_transitions=len(parent),first_query_values=[child[(0,-1,-1)],child[(-1,0,-1)],child[(-1,-1,0)]],
                optimum=opt,training=output)
if __name__=='__main__':print(json.dumps(run(),indent=2))
