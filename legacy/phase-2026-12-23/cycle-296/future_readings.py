"""Endogenous value of future observations supplied by surviving clients."""
from pathlib import Path
from functools import lru_cache
import json,sys
import numpy as np
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'cycle-288'))
from inheritance import rebuild,exact_physical_weights
W=np.arange(256);pc=np.array([int(w).bit_count() for w in W])
def future(model,held,paid):
    # Contributions in twentieths of a forecast unit, aggregated before division.
    @lru_cache(None)
    def stop(m,v):
        sel=(W&m)==v;ws=W[sel];wt=model[sel];nh=held[sel]
        ones=[int(wt@(ws>>i&1)) for i in range(8)]
        pred=sum(1<<i for i,n in enumerate(ones) if 2*n>int(wt.sum()))
        correct=8-pc[ws^pred]
        return (20*int(wt@correct),20*int(nh@correct))
    vf=[0]*256;vh=[0]*256;routes={}
    best_at={}
    for m in sorted(range(256),key=int.bit_count,reverse=True):
        f=h=0
        for v in set((W&m).tolist()):
            best=stop(m,v);act=-1
            if paid:
                sel=(W&m)==v
                cost=(3*int(model[sel].sum()),3*int(held[sel].sum()))
                for i in range(8):
                    b=1<<i
                    if m&b:continue
                    l,r=(best_at[m|b,v],best_at[m|b,v|b]) if paid==8 else (stop(m|b,v),stop(m|b,v|b))
                    pair=(l[0]+r[0]-cost[0],l[1]+r[1]-cost[1])
                    if pair[0]>best[0]:best=pair;act=i
            best_at[m,v]=best;f+=best[0];h+=best[1]
            routes[f'{m},{v}']=act
        vf[m]=f;vh[m]=h
    return vf,vh,routes
def planner(model,held,vf,vh,mode):
    # Integer objectives. L=280 is divisible by all eight-site binomial coefficients.
    from math import lcm,comb
    L=lcm(*(comb(8,k) for k in range(9)))
    def payoff(vec):
        totals=[sum(vec[m] for m in range(256) if pc[m]==k) for k in range(9)]
        if mode=='anonymous':return [totals[pc[m]]*(L//comb(8,int(pc[m]))) for m in range(256)]
        return [L*v for v in vec]
    value=payoff(vf);real=payoff(vh);norm=np.array([v-min(value) for v in value],dtype=object)
    digits=[np.array([(int(v)>>(16*i))&65535 for v in norm],dtype=np.int64) for i in range(4)]
    assert max(norm)<2**64
    route={}
    @lru_cache(None)
    def solve(m,v):
        ws=W[(W&m)==v];wt=model[ws];mass=int(wt.sum())
        obj=quality=0;acts=[]
        for j in range(8):
            t=ws^(255*(ws>>j&1));success=255^W[:,None]^t
            q=pc[success]@wt
            if mode=='beneficiary':score=q
            else:score=sum((d[success]@wt).astype(object)*(1<<(16*i)) for i,d in enumerate(digits))
            # On objective ties, minimize present errors.
            ids=np.flatnonzero(score==max(score));a=int(ids[np.argmax(q[ids])])
            obj+=int(score[a]);quality+=int(q[a]);acts.append(a)
        best=(obj,quality,0);dec=(-1,acts)
        if m.bit_count()<2:
            for i in range(8):
                b=1<<i
                if m&b:continue
                l=solve(m|b,v);r=solve(m|b,v|b)
                cand=(l[0]+r[0],l[1]+r[1],l[2]+r[2]-mass)
                if cand>best:best=cand;dec=(i,[])
        route[m,v]=dec;return best
    solve(0,0)
    def eval_on(law,vec,anonvec):
        hist=[0]*256;reads=0
        for w,n in enumerate(law.tolist()):
            m=v=0
            while route[m,v][0]!=-1:
                b=1<<route[m,v][0];m|=b;v=w&m
            reads+=n*m.bit_count()
            for j,a in enumerate(route[m,v][1]):hist[255^a^w^(255*(w>>j&1))]+=n
        D=sum(hist)
        return dict(errors=sum(n*(8-int(pc[s])) for s,n in enumerate(hist))/D,reads=8*reads/D,
                    future=sum(x*y for x,y in zip(hist,vec))/(D*L*20*int(sum(law))),
                    anonymous_future=sum(x*y for x,y in zip(hist,anonvec))/(D*L*20*int(sum(law))),hist=hist)
    def anon(vec):
        return [sum(vec[x] for x in range(256) if pc[x]==pc[m])*(L//comb(8,int(pc[m]))) for m in range(256)]
    return dict(fit=eval_on(model,value,anon(vf)),target=eval_on(held,real,anon(vh)),
                route={f'{m},{v}':d for (m,v),d in route.items()})
def run():
    data=json.loads((HERE.parent/'cycle-288/results.json').read_text());stages=data['stages']
    branch=next(x for x in data['fresh'] if x['method']=='uniform_completion')
    stages=stages+[dict(log=stages[-1]['log']+branch['log'],winner='uniform_completion',votes=stages[-1]['votes'])]
    out=[]
    for s in stages:
        a=rebuild(s['log'],s['winner'],s['votes']);model=np.array([1+256*a.archive.get(w,0) for w in W])
        held=exact_physical_weights()
        for paid in [0,1,8]:
            vf,vh,routes=future(model,held,paid)
            policies={m:planner(model,held,vf,vh,m) for m in ('beneficiary','identified','anonymous')}
            out.append(dict(n=len(s['log']),paid=paid,model=model.tolist(),future_fit=vf,future_target=vh,
                            research=routes,policies=policies))
            print(len(s['log']),paid,[(m,round(p['target']['errors'],4),round(p['target']['future'],4),round(p['target']['anonymous_future'],4)) for m,p in policies.items()],flush=True)
    return out
if __name__=='__main__':
    (HERE/'results.json').write_text(json.dumps(run())+'\n')
