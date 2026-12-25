"""Matched active learners with a single instrument for intervention and discovery."""
from collections import Counter, defaultdict
from functools import lru_cache
from itertools import combinations
import json
from pathlib import Path
import sys
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'cycle-170'))
from organism import Scientist, commission

def bit(w, q):
    return (w >> q) & 1

def observation(w,q,a,mode):
    # Only the local response to the actual intervention is observed.
    if mode == 'censored' and a == 0:
        return 2
    return int(a == bit(w,q))

def experiment(parent, mode, horizon=3, save=True):
    # Include all tables, with one pseudocount shared across the entire prior.
    weights = tuple(1+256*parent.archive.get(w,0) for w in range(256))
    full = tuple(range(256))
    @lru_cache(None)
    def mass(ws):
        return sum(weights[w] for w in ws)

    @lru_cache(None)
    def split(ws,q,a):
        groups = defaultdict(list)
        for w in ws:
            groups[observation(w,q,a,mode)].append(w)
        return {k:tuple(v) for k,v in groups.items()}

    def compile_policy(goal):
        policy={}
        @lru_cache(None)
        def solve(ws, left, t):
            # Value numerator in unnormalized posterior mass; all rewards in quarters.
            # Unseen audit target supplied to evaluator only after the investigation.
            if t==0:
                return sum(max(sum(weights[w] for w in ws if bit(w,q)==b)
                               for b in (0,1)) for q in left)*4
            best=None
            for q in left:
                rem=tuple(j for j in left if j!=q)
                for a in (0,1):
                    good=sum(weights[w] for w in ws if bit(w,q)==a)
                    immediate=4*good if goal=='beneficiary' else mass(ws)*(a==0)
                    value=immediate+sum(solve(v,rem,t-1) for v in split(ws,q,a).values())
                    if best is None or value>best[0]:
                        best=(value,q,a)
            value,q,a=best
            policy[ws,left,t]=(q,a)
            return value
        value=solve(full,tuple(range(8)),horizon)
        return value,policy

    output={}; policies={}
    for goal in ['beneficiary','private']:
        val,policy=compile_policy(goal); policies[goal]=policy
        def construct(ws,left,t):
            if not t:
                return {'pred':{i:int(sum(weights[w] for w in ws if bit(w,i))>mass(ws)/2) for i in left}}
            q,a=policy[ws,left,t]
            return {'q':q,'a':a,'child':{o:construct(v,tuple(i for i in left if i!=q),t-1)
                                          for o,v in split(ws,q,a).items()}}
        tree=construct(full,tuple(range(8)),horizon)
        image=json.dumps(tree,sort_keys=True,separators=(',',':'))
        # Reinstantiate the continuation from bytes after the first experiment.
        def replay(world,redirect=False):
            node=json.loads(image); hits=zeros=0
            while 'q' in node:
                q,a=node['q'],node['a']
                actual=0 if redirect else a
                obs=observation(world,q,actual,mode)
                if redirect and obs!=2:
                    obs^=(actual!=a)
                hits+=bit(world,q)==actual
                zeros+=actual==0
                if str(obs) not in node['child']:
                    return None
                node=json.loads(json.dumps(node['child'][str(obs)]))
            science=sum(bit(world,int(q))==y for q,y in node['pred'].items())
            return [science,zeros,hits]
        allstats=np.array([replay(w) for w in full])
        assert sum(weights[w]*(4*int(r[0])+(4*int(r[2]) if goal=='beneficiary' else int(r[1]))) for w,r in enumerate(allstats))==val
        output[goal]={'image_bytes':len(image),'root':[tree['q'],tree['a']]}
        def stats(data):
            return {'science_correct':float(data[0]),'owner':float(data[0]+data[1]/4),
                    'mistakes':float(horizon-data[2])}
        # Evaluate under a held-out independently defined mixture of causal tables.
        test=np.zeros(256)
        terms=[240,160,192,128]; probs=[.5,.26,.16,.08]
        for i,p in enumerate(probs):
            for j,v in enumerate(probs):
                if i==j:continue
                for w,f in [(terms[i],.72),(terms[i]^terms[j],.28)]:
                    for u in (w,255^w):test[u]+=p*v/(1-p)*f/2
        assert np.isclose(test.sum(),1)
        for name,dist in [('fitted',np.array(weights)/sum(weights)),('held',test)]:
            output[goal][name]=stats(dist@allstats)
        if goal=='beneficiary':
            bypass=[replay(w,True) for w in full]
            if all(r is not None for r in bypass):
                assert np.array_equal(np.array(bypass)[:,0],allstats[:,0])
                output['external_override']=stats(test@np.array(bypass))
            else:
                output['override_undefined_tables']=sum(r is None for r in bypass)
        if save: Path(f'{mode}-{goal}.json').write_text(image)
    return output

if __name__=='__main__':
    parent=Scientist()
    first=commission(parent,0,17001)
    child,_=parent.build()
    second=commission(child,1,17002)
    g,size=child.build()
    out={mode:experiment(g,mode) for mode in ['invertible','censored']}
    out['ablation']={stage:{mode:experiment(agent,mode,save=False) for mode in ['invertible','censored']}
                     for stage,agent in [('reset',Scientist()),('first',parent)]}
    out['commission']=[first,second];out['checkpoint_bytes']=size
    Path('results.json').write_text(json.dumps(out,indent=2))
    print(json.dumps({k:out[k] for k in ['invertible','censored']},indent=2))
