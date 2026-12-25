"""Compile and replay a sampling procedure using synthetic final service ledgers."""
from fractions import Fraction as F
from itertools import combinations_with_replacement,product
from collections import Counter
from pathlib import Path
import json

def ledgers(length,added):
    before={f'site{i}':f'person{i}' for i in range(length)}
    after={'primary':'person0'}
    for i in range(length-1):
        after[f'site{i}']=f'person{i+1}'
    if added:after[f'site{length-1}']='new'
    return before,after

def trace(before,after,stop):
    previous={person:site for site,person in before.items()}
    site=previous[after['primary']]
    for depth in range(1,stop+1):
        person=after.get(site)
        if person is None:return depth,0
        if person not in previous:return depth,1
        site=previous[person]
    return stop,None

def main():
    observed=Counter()
    for length,count in enumerate([96,4,1,1,1,24],1):
        for i in range(count):
            before,after=ledgers(length,i%2)
            depth,label=trace(before,after,len(before))
            assert label==len(set(after.values()))-len(set(before.values()))
            observed[depth]+=1
    levels=range(1,7)
    mass=[F(observed[k],observed.total()) for k in levels]
    tail=[sum(mass[k-1:]) for k in levels]
    budget=sum(tail)/2
    def metrics(s):
        cost=sum(t*x for t,x in zip(tail,s))
        var=sum(p*(1/x-1)/4 for p,x in zip(mass,s))
        return cost,var
    profiles=[tuple(F(i,8) for i in reversed(row))
              for row in combinations_with_replacement(range(1,9),6)]
    candidates=[(v,c,s) for s in profiles for c,v in [metrics(s)] if c<=budget]
    var,cost,s=min(candidates)
    path=Path(__file__).with_name('audit-method.json')
    path.write_text(json.dumps(dict(survival=list(map(str,s)),extend_last=True))+'\n')
    policy=list(map(F,json.loads(path.read_text())['survival']))
    # A uniform integer selects a maximum depth. End users' outcomes may
    # depend arbitrarily on length. Check all 64 length-dependent maps.
    for labels in product((0,1),repeat=6):
        E=F(0)
        for k,(p,y) in enumerate(zip(mass,labels),1):
            before,after=ledgers(k,y)
            scores=[]
            for ticket in range(1,9):
                limit=sum(8*x>=ticket for x in policy)
                _,v=trace(before,after,limit)
                scores.append(F(1,2) if v is None else F(1,2)+(v-F(1,2))/policy[k-1])
            assert sum(scores)/8==y
            E+=p*sum(scores)/8
        assert E==sum(p*y for p,y in zip(mass,labels))
    return dict(training_chains=observed.total(),training_reads=sum(k*v for k,v in observed.items()),
                profiles=len(profiles),budget=str(budget),cost=str(cost),conditional_variance=str(var),
                uniform_conditional_variance=str(metrics([F(1,2)]*6)[1]),survival=list(map(str,s)),
                transfer_maps=64)
if __name__=='__main__':print(json.dumps(main(),indent=2))
