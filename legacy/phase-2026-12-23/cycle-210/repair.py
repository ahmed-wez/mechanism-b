"""Synthesize and physically replay fault-localization trees for amended successors."""
import ast,csv,itertools,json,sys
from pathlib import Path
from functools import lru_cache
from fractions import Fraction
import numpy as np
p=Path(__file__).parent
with open(sys.argv[1],encoding='utf-8-sig') as f:
    rules=[tuple(map(int,ast.literal_eval(row['rule_choice']))) for row in csv.DictReader(f,delimiter=';') if row['rule_choice']]
ix=np.random.default_rng(209).permutation(len(rules))
goals=[rules[i] for i in ix[51:]]
base=tuple(range(6))
worlds=[base]
for a,b in itertools.combinations(base,2):
    w=list(base);w[a],w[b]=w[b],w[a];worlds.append(tuple(w))
weights=[15]+[1]*15
@lru_cache(None)
def synthesize(goal):
    actions=[tuple(goal[f] for f in w) for w in worlds] # each transposition is self-inverse
    @lru_cache(None)
    def dp(ids):
        if len({actions[i] for i in ids})==1:return 0,{'report':actions[ids[0]]}
        options=[]
        for f in base:
            groups={}
            for i in ids:groups.setdefault(worlds[i][f],[]).append(i)
            if len(groups)<2:continue
            subs={reading:dp(tuple(group)) for reading,group in groups.items()}
            cost=sum(weights[i] for i in ids)+sum(v[0] for v in subs.values())
            options.append((cost,f,{'probe':f,'next':{v:a[1] for v,a in subs.items()}}))
        cost,_,tree=min(options,key=lambda t:t[:2])
        return cost,tree
    cost,tree=dp(tuple(range(16)))
    return cost,tree
def execute(tree,w):
    n=0
    while 'probe' in tree:
        n+=1
        tree=tree['next'][w[tree['probe']]]
    return n,tree['report']
counts=0;resets=0;bad=0;unique=0
for goal in goals:
    cost,tree=synthesize(goal)
    for i,w in enumerate(worlds):
        n,action=execute(tree,w)
        assert all(action[w[f]]==goal[f] for f in base)
        counts+=weights[i]*n
        bad+=weights[i]*sum(goal[w[f]]!=goal[f] for f in base)
    assert sum(weights[i]*execute(tree,w)[0] for i,w in enumerate(worlds))==cost
    resets+=6-max(goal.count(v) for v in goal)
identity_cost,identity_tree=synthesize(tuple(range(1,7)))
out=dict(rules=len(goals),worlds=len(worlds),weighted_work=counts,mean_work=counts/(30*len(goals)),
    reset_mean=resets/len(goals),universal_mean=identity_cost/30,
    blind_error=bad/(30*len(goals)*6),executions=len(goals)*16,
    trees={','.join(map(str,g)):synthesize(g)[1] for g in sorted(set(goals))})
(p/'repair.json').write_text(json.dumps(out,indent=2)+'\n')
print({k:v for k,v in out.items() if k!='trees'})
