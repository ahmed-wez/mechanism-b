"""Exact decision-directed beneficiary interviews after private nursery science."""
from functools import cache
from itertools import permutations, combinations_with_replacement
from pathlib import Path
import json, sys
sys.path.insert(0,str(Path(__file__).resolve().parent.parent/'cycle-379'))
from renewal import exact_physical_weights
import numpy as np

assign=list(permutations((1,3,5,7)))
actions=list(combinations_with_replacement(range(5),2))
law=exact_physical_weights()
worlds=np.flatnonzero(law)
mass=law[worlds]
bits=(worlds[:,None]>>np.arange(8))&1
u=np.column_stack((np.zeros(len(worlds),int),bits[:,::2]))
a,b=np.array(actions).T
gross=u[:,a]+u[:,b]
def harmed(r):
    flags=np.column_stack((np.zeros(len(worlds),int),bits[:,r]))
    return (flags[:,a]|flags[:,b]).astype(bool)
harm=np.array([harmed(r) for r in assign])
alive=gross[None,:,:]*(~harm)
# Oracle grants complete nursery physics to every strategy. Verify the private
# simulator really identifies physics from exhaustive factual interventions.
physics_classes=len({table.tobytes() for table in alive})
queries={}
for w in range(len(worlds)):
    for j,pair in enumerate(actions):
        mask=sum(1<<i for i in range(24) if harm[i,w,j])
        if 0<mask<(1<<24)-1:queries.setdefault(mask,(w,j))
def run(k):
    safe_births=np.where(harm,-1,alive[k][None,:,:])
    best=safe_births.max(axis=2)
    ok=(safe_births==best[:,:,None])
    @cache
    def policy(group):
        common=np.logical_and.reduce([ok[i] for i in range(24) if group>>i&1])
        if common.any(1).all():
            return tuple(common.argmax(1))
        return None
    @cache
    def plan(group,identify):
        if (len({harm[i].tobytes() for i in range(24) if group>>i&1})==1 if identify else policy(group) is not None):
            return 0,None
        values=[]
        for q in queries:
            yes=group&q;no=group^yes
            if yes and no:
                cost=group.bit_count()+plan(yes,identify)[0]+plan(no,identify)[0]
                values.append((cost,q))
        return min(values)
    full=(1<<24)-1
    costs=[];depths=[];leaves=set();traces=[]
    for i in range(24):
        g=full;trace=[]
        while (q:=plan(g,False)[1]) is not None:
            w,j=queries[q]
            # Execute against a separate scalar witness, disclosing one bit.
            actual=any((int(worlds[w])>>assign[i][act-1])&1 for act in actions[j] if act)
            trace.append([int(worlds[w]),actions[j],actual])
            g=g&q if actual else g&~q
        leaves.add(g);depths.append(len(trace));traces.append(trace)
        picks=policy(g)
        for t,pick in enumerate(picks):
            panel=int(worlds[t])
            def consequences(pair):
                loss=any((panel>>assign[i][act-1])&1 for act in pair if act)
                dead=any((panel>>assign[k][act-1])&1 for act in pair if act)
                births=sum((panel>>(2*act-2))&1 for act in pair if act)*(not dead)
                return loss,births
            loss,births=consequences(actions[pick])
            assert not loss and births==max(y for x,y in map(consequences,actions) if not x)
        gap=int(mass@(alive[k].max(axis=1)-best[i]))
        costs.append(gap)
    assert sum(depths)==plan(full,False)[0]
    return dict(nursery=assign[k],decision_queries=sum(depths),identify_queries=plan(full,True)[0],
                leaves=len(leaves),depths=depths,foregone_brood_numerators=costs,traces=traces)
if __name__=='__main__':
    print(json.dumps(dict(physics_classes=physics_classes,mandate_classes=len({table.tobytes() for table in harm}),mass=int(sum(mass)),worlds=worlds.tolist(),reports=[run(k) for k in range(24)])))
