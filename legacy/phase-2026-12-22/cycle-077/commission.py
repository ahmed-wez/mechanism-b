"""Infer shared update authority by reversible writes and independent endpoint reads."""
from fractions import Fraction as F
from functools import lru_cache
from itertools import combinations
from pathlib import Path
import json,sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'cycle-076'))
from discovery import observe,pairings
W=tuple(pairings((0,1,2,3)))
def partitions(labels):
    if not labels:yield ();return
    first,*rest=labels
    for tail in partitions(rest):
        yield ((first,),)+tail
        for j,g in enumerate(tail):
            yield tail[:j]+((first,)+g,)+tail[j+1:]
class Rig:
    def __init__(self,blocks):
        self.blocks=blocks
        self.owner={s:g for g,group in enumerate(blocks) for s in group}
        self.settings=[0]*len(blocks)
    def write(self,s,step):
        g=self.owner[s];self.settings[g]=(self.settings[g]+step)%3
    def known_pair(self,s):
        return observe(W[self.settings[self.owner[s]]],(1,),0)==-1
    def experiment(self,writes,reads):
        before=self.settings.copy()
        for s in writes:self.write(s,1)
        result=tuple(self.known_pair(s) for s in reads)
        for s in reversed(writes):self.write(s,-1)
        assert self.settings==before
        return result
def design(n):
    sites=tuple(range(n));models=list(partitions(sites))
    sets=[s for k in range(1,n+1) for s in combinations(sites,k)]
    experiments=[(w,r) for w in sets for r in sets]
    # Costs in calibration units: two for reserving a maintenance window,
    # one per addressed write (including the inverse) and one per endpoint test.
    cost=[2+2*len(w)+len(r) for w,r in experiments]
    observations=[[Rig(model).experiment(w,r) for model in models] for w,r in experiments]
    @lru_cache(None)
    def best(ids):
        if len(ids)==1:return F(0),None
        ans=(F(100000),None)
        for j,obs in enumerate(observations):
            groups={}
            for i in ids:groups.setdefault(obs[i],[]).append(i)
            if len(groups)==1:continue
            score=cost[j]+sum(F(len(g),len(ids))*best(tuple(g))[0] for g in groups.values())
            if score<ans[0]:ans=score,j
        return ans
    start=tuple(range(len(models)))
    policy={}
    def record(ids):
        tag=','.join(map(str,ids))
        if tag in policy or len(ids)==1:return
        _,j=best(ids)
        policy[tag]=experiments[j]
        for ans in {observations[j][i] for i in ids}:
            record(tuple(i for i in ids if observations[j][i]==ans))
    record(start)
    return dict(models=models,policy=policy,expected_cost=str(best(start)[0]))
def replay(method):
    models=method['models'];total=0;paths=[]
    for index,model in enumerate(models):
        rig=Rig(model);ids=tuple(range(len(models)));spent=0;trials=0
        while len(ids)>1:
            w,r=method['policy'][','.join(map(str,ids))]
            observation=rig.experiment(w,r)
            ids=tuple(i for i in ids if Rig(models[i]).experiment(w,r)==observation)
            spent+=2+2*len(w)+len(r);trials+=1
        assert ids==(index,)
        total+=spent;paths.append((trials,spent))
    assert F(total,len(models))==F(method['expected_cost'])
    return paths
if __name__=='__main__':
    m=design(4);p=Path(__file__).with_name('commission-method.json')
    p.write_text(json.dumps(m,indent=2)+'\n')
    paths=replay(json.loads(p.read_text()))
    print(json.dumps(dict(partitions=len(paths),expected_cost=m['expected_cost'],
                    max_cost=max(c for _,c in paths),max_trials=max(t for t,_ in paths),
                    first=m['policy'][','.join(map(str,range(len(paths))))],
                    naive_pair_cost=6*5,paths=paths),indent=2))
