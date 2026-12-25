"""Check costs against the complete set of 720 wiring permutations."""
import ast,csv,itertools,json,sys
from collections import Counter,defaultdict
from functools import lru_cache
from pathlib import Path
import numpy as np
p=Path(__file__).parent
out=json.loads((p/'results.json').read_text())
with open(sys.argv[1],encoding='utf-8-sig') as f:
    programs=[tuple(map(int,ast.literal_eval(row['rule_choice']))) for row in csv.DictReader(f,delimiter=';') if row['rule_choice']]
ix=np.random.default_rng(209).permutation(len(programs))
train=[programs[i] for i in ix[:51]]
parents=[r for r in train if r!=(1,2,3,4,5,6)]
children=[programs[i] for i in ix[51:]]
perms=list(itertools.permutations(range(6)))
@lru_cache(None)
def enumerate_remaining(mask,rule):
    unknown=[i for i in range(6) if mask>>i&1]
    # Hold observed channels fixed; enumerate every completion of the unknown assignment.
    outputs={tuple(rule[f] for f in perm) for perm in itertools.permutations(unknown)}
    for k in range(len(unknown)+1):
        for q in itertools.combinations(range(len(unknown)),k):
            by={}
            for perm in itertools.permutations(unknown):
                obs=tuple(perm.index(unknown[i]) for i in q)
                act=tuple(rule[f] for f in perm)
                if obs in by and by[obs]!=act:break
                by[obs]=act
            else:return k
    raise AssertionError
weighted=0;only=0;decline=0
for parent in parents:
    valid=[m for m in range(1,64) if enumerate_remaining(m,parent)==0]
    def cost(m):
        return 51*(6-m.bit_count())+2*sum(enumerate_remaining(m,r) for r in train)
    mask=min(valid,key=cost)
    assert mask.bit_count()==1
    for child in children:
        groups=[sum(1<<i for i in range(6) if parent[i]==v) for v in set(parent)]
        only+=sum(enumerate_remaining(m,child) for m in groups)
        weighted+=6-mask.bit_count()+2*enumerate_remaining(mask,child)
        decline+=sum(a!=b for a,b in zip(parent,child))
assert weighted==5200 and decline==out['different']
assert all(enumerate_remaining(63,r)==6-max(Counter(r).values()) for r in set(programs))
result=dict(pairs=len(parents)*len(children),cost2=weighted,output_only_later_queries=only,
   minimum_current_early=sum(enumerate_remaining(63,r) for r in parents)*len(children),
   compared_channels=6*len(parents)*len(children),differ=decline,checked_subproblems=enumerate_remaining.cache_info().currsize)
(p/'checks.json').write_text(json.dumps(result,indent=2)+'\n')
print(result)
# A changed probe reveals both endpoints, so only the all-unchanged path needs
# an ordering. Independently minimize over all 720 orders, without the tree DP.
def ordered_cost(order,goal):
    k=0
    while len({goal[f] for f in order[k:]})>1:k+=1
    return 15*k+sum(min(k,i+1) for i in range(6) for j in range(i+1,6))
costs={r:min(ordered_cost(perm,r) for perm in perms) for r in set(children)}
assert sum(costs[r] for r in children)==json.loads((p/'repair.json').read_text())['weighted_work']
result['verified_repair_weighted_work']=sum(costs[r] for r in children)
(p/'checks.json').write_text(json.dumps(result,indent=2)+'\n')
