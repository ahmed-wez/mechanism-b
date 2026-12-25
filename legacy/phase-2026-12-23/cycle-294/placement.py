"""Learned investigator under a late assignment of scarce continuation slots."""
from pathlib import Path
from functools import lru_cache
from fractions import Fraction as F
from itertools import combinations
import json,sys
import numpy as np
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'cycle-288'))
from inheritance import rebuild,exact_physical_weights
W=np.arange(256);pop=np.array([int(w).bit_count() for w in W])
dist=pop[W[:,None]^W]
sites=range(8)
def optimize(a,mode,roles=(),budget=2,expose=False):
    law=np.array([1+256*a.archive.get(w,0) for w in W]);route={};terminal={}
    # The public anchor is announced after all instrumentation. Eight
    # assignment jobs per specimen share the same pair of physical readings.
    @lru_cache(None)
    def node(m,v):
        ws=W[(W&m)==v];wt=law[ws];mass=int(wt.sum())
        utility=quality=0;acts=[]
        for j in sites:
            target=ws^(255*(ws>>j&1))
            err=dist[:,target]@wt
            if mode=='two_hidden':
                d=dist[:,target];benefit=(56-d*(d-1))@wt
            elif mode=='one_known':
                benefit=(((W[:,None]^target)>>roles[0]&1)==0)@wt
            elif mode=='two_known':
                e=W[:,None]^target
                benefit=(((e>>roles[0]&1)*(e>>roles[1]&1))==0)@wt
            else:benefit=8*mass-err
            eligible=np.flatnonzero(benefit==benefit.max())
            action=int(eligible[np.argmin(err[eligible])])
            utility+=int(benefit[action]);quality+=8*mass-int(err[action]);acts.append(action)
        best=(utility,quality,0);decision=(-1,acts)
        terminal[m,v]=(best,decision)
        if m.bit_count()<budget:
            for j in sites:
                b=1<<j
                if m&b:continue
                left=node(m|b,v);right=node(m|b,v|b)
                candidate=(left[0]+right[0],left[1]+right[1],left[2]+right[2]-mass)
                if candidate>best:best=candidate;decision=(j,[])
        route[m,v]=decision
        return best
    opt=node(0,0)
    if expose:return node,route,terminal
    def score(wt):
        saved=mistakes=read=prob_any=0
        for w,n in enumerate(wt.tolist()):
            m=v=0
            while route[m,v][0]!=-1:
                b=1<<route[m,v][0];m|=b;v=w&m
            read+=n*m.bit_count()
            for j,act in enumerate(route[m,v][1]):
                target=w^(255*(w>>j&1));e=target^act;k=e.bit_count()
                mistakes+=n*k
                if mode=='two_hidden':s=F(56-k*(k-1),56)
                elif mode=='one_known':s=1-(e>>roles[0]&1)
                elif mode=='two_known':s=1-(e>>roles[0]&1)*(e>>roles[1]&1)
                else:s=F(8-k,8)
                saved+=n*s;prob_any+=n*(k>0)
        D=8*int(sum(wt))
        return dict(survival=float(saved/D),errors=mistakes/D,reads=8*read/D,any_error=prob_any/D)
    fit=score(law);held=score(exact_physical_weights())
    denom={'two_hidden':56,'one_hidden':8,'one_known':1,'two_known':1}[mode]
    assert abs(fit['survival']-opt[0]/(8*denom*int(sum(law))))<1e-10
    return dict(fit=fit,target=held,first=route[0,0][0],
                route={f'{m},{v}':val for (m,v),val in route.items()})
def run():
    records=json.loads((HERE.parent/'cycle-288/results.json').read_text())
    stages=records['stages'];fresh=next(b for b in records['fresh'] if b['method']=='uniform_completion')
    stages=stages+[dict(log=stages[-1]['log']+fresh['log'],winner='uniform_completion',votes=stages[-1]['votes'])]
    out=[]
    for stage in stages:
        a=rebuild(stage['log'],stage['winner'],stage['votes'])
        group={}
        for mode,config in [('one_hidden',[()]),('two_hidden',[()]),('one_known',[(i,) for i in sites]),
                            ('two_known',list(combinations(sites,2)))]:
            group[mode]=[dict(roles=roles,**optimize(a,mode,roles)) for roles in config]
        out.append(dict(n=len(stage['log']),data=group))
        for k,rows in group.items():
            print(len(stage['log']),k,[(law,[round(np.mean([r[law][s] for r in rows]),4) for s in ('survival','errors')]) for law in ('fit','target')],flush=True)
    return out
if __name__=='__main__':
    rs=run();(HERE/'results.json').write_text(json.dumps(rs)+'\n')
