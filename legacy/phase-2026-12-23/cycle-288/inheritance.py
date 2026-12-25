"""Select a partial-observation estimator prospectively and rebuild the scientist."""
from pathlib import Path
from collections import Counter
import sys,json
import numpy as np
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'cycle-284'))
from selection import Scientist,assay,commission,plan,replay,exact_physical_weights
sys.path.insert(0,str(HERE.parent/'cycle-170'))
from organism import physical
W=np.arange(256)
methods=('complete','uniform_completion','likelihood')
def fit(log):
    full=np.full(256,1/256)
    partial=Counter()
    for mask,v in log:
        if mask==255:full[v]+=1
        else:partial[mask,v]+=1
    p=full/full.sum()
    if not partial:return dict.fromkeys(methods,p)
    match=np.array([(W&m)==v for m,v in partial],float)
    n=np.array(list(partial.values()))
    def step(q):
        nxt=full+q*((n/(match@q))@match)
        return nxt/nxt.sum()
    uniform=step(np.ones(256)/256)
    for i in range(2000):
        new=step(p)
        if np.max(abs(new-p))<1e-10:break
        p=new
    else:raise RuntimeError('fit failed to converge')
    return dict(zip(methods,(full/full.sum(),uniform,new)))
def rebuild(log,mode,votes):
    a=Scientist()
    a.votes=[v.copy() for v in votes]
    if mode=='complete':
        a.archive=dict(Counter(v for m,v in log if m==255))
    else:
        q=fit(log)[mode]
        # Symmetric nearest-integer representation; negligible common smoothing
        # by the inherited planner. Do not award remainder counts by world index.
        a.archive={i:int(n) for i,n in enumerate(np.rint(2**20*q)) if n}
    return a
def issue(agent,phase,seed):
    rng=np.random.default_rng(seed)
    for _ in range(36):
        w=physical(rng,phase)
        tree=agent.design();pred,m=assay(tree,w)
        items=[(i,n) for i,n in agent.archive.items() if i&m==w&m]
        def ambiguity(b):
            pos=sum(n for i,n in items if i>>b&1)
            return min(pos,sum(n for _,n in items)-pos)
        j=max((j for j in range(8) if not m>>j&1),key=ambiguity)
        m|=1<<j
        if (pred^w)>>j&1 or not agent.archive:
            m=255;agent.archive[w]=agent.archive.get(w,0)+1
        cue=int(rng.integers(3));agent.votes[cue][(0,1,1)[cue]]+=1
        yield m,w&m
def collect():
    log=[];agent=Scientist();ref=Scientist();stages=[]
    scores=dict.fromkeys(methods,0.)
    for ph in (0,1):
        for m,v in issue(agent,ph,17001+ph):
            models=fit(log);ok=(W&m)==v
            for k,p in models.items():scores[k]-=np.log2(p[ok].sum())
            log.append((m,v))
        orig=commission(ref,ph,17001+ph)
        agent,_=agent.build()
        assert agent==ref and sum(m.bit_count() for m,v in log[-36:])==orig['reads']
        stages.append(dict(scores=scores.copy(),packet_bytes=2*len(log),log=list(log),votes=[r.copy() for r in agent.votes]))
    return stages
def run():
    stages=collect();law=exact_physical_weights();branches=[]
    for stage in stages:
        log=[tuple(x) for x in np.frombuffer(bytes(k for rec in stage['log'] for k in rec),dtype=np.uint8).reshape(-1,2).tolist()]
        assert log==stage['log']
        winner=min(stage['scores'],key=stage['scores'].get)
        stage['winner']=winner
        stage['rows']={}
        for method in methods:
            a=rebuild(log,method,stage['votes'])
            rows={}
            for name,fr,fa in [('faithful',True,True),('override',True,False),('direct',False,False)]:
                policy,val,_,_=plan(a,fr,fa)
                rows[name]=dict(fitted=val,held=replay(policy,law))
            stage['rows'][method]=rows
    # Fresh deployment-like research commission. Rebuild from the complete log
    # after each new observation so fractional estimates do not act as sample sizes.
    last=stages[-1]
    for method in dict.fromkeys(['complete',last['winner'],'likelihood']):
        for seed in range(28801,28809):
            log=list(last['log']);votes=[v.copy() for v in last['votes']]
            rng=np.random.default_rng(seed)
            cost=0;score=0.;new_full=0
            for _ in range(36):
                a=rebuild(log,method,votes)
                w=physical(rng,2);pred,m=assay(a.design(),w)
                q=fit(log)[method]
                compatible=(W&m)==(w&m);post=q*compatible
                j=max((j for j in range(8) if not m>>j&1),key=lambda j:min(post[(W>>j&1)==1].sum(),post[(W>>j&1)==0].sum()))
                m|=1<<j
                if (pred^w)>>j&1:m=255;new_full+=1
                score-=np.log2(q[(W&m)==(w&m)].sum())
                log.append((m,w&m));cost+=m.bit_count()
                cue=int(rng.integers(3));votes[cue][(0,1,1)[cue]]+=1
            a=rebuild(log,method,votes)
            pol,_,_,_=plan(a,True,True)
            branches.append(dict(method=method,seed=seed,reads=cost,mapped=new_full,transcript_bits=score,
                                 held=replay(pol,law),log=log[72:]))
    return dict(stages=stages,fresh=branches)
if __name__=='__main__':
    out=run();(HERE/'results.json').write_text(json.dumps(out,indent=2)+'\n')
    from fractions import Fraction
    for s in out['stages']:
        print(s['scores'],s['winner'])
        for m,rr in s['rows'].items():
            print(m,[(k,round(v['held']['correct'],3),round(v['held']['errors'],3),round(float(Fraction(v['held']['lifetime'])),3)) for k,v in rr.items()])
    for b in out['fresh']:print(b['method'],b['reads'],b['mapped'],b['held']['correct'])
