"""Acquire and transfer a sufficient intervention set for a bounded learner family."""
from itertools import combinations, product
from pathlib import Path
from collections import Counter
import json
from fractions import Fraction as F

contexts=list(product(range(2),repeat=2))
target=tuple(h for h,p in contexts)
rules=list(product(range(2),repeat=4))
monotone=[r for r in rules if r[0]<=min(r[1:3]) and max(r[1:3])<=r[3]]
code=json.loads((Path(__file__).resolve().parent.parent/'cycle-322/successor.json').read_text())['encoder']

class Learner:
    def __init__(self,checkpoint):
        self.state=json.loads(checkpoint)
    def construct(self):
        return Learner(json.dumps(self.state))
    def adapt(self,h,p):
        # Four labeled reference specimens. Scientific encoder shared across types.
        for x in range(4):
            sign=self.state['update'][2*h+p]
            self.state['actions'][code[x]]=sign ^ ((x&3).bit_count()%2)
    def act(self,x):
        return self.state['actions'][code[x]]

def parent(rule):
    return Learner(json.dumps(dict(actions=[0]*4,update=rule)))

def assay(learner,context):
    child=learner.construct()
    child.adapt(*context)
    # Deploy on four previously unobserved complements. Recover update direction
    # from observed decisions and known physical reference, never reading rule.
    values=[child.act(x)^((x&3).bit_count()%2) for x in range(4,8)]
    assert len(set(values))==1
    return values[0]

def design(family):
    reference=parent(target)
    records=[tuple(assay(parent(r),c) for c in contexts) for r in family]
    truth=tuple(assay(reference,c) for c in contexts)
    for size in range(5):
        for subset in combinations(range(4),size):
            if all(all(row[i]==truth[i] for i in subset)==(row==truth) for row in records):
                return list(subset)

def validate(subset):
    selected=[]
    for r in rules:
        source=parent(r)
        if all(assay(source,contexts[i])==target[i] for i in subset):
            selected.append(r)
    return selected

if __name__=='__main__':
    procedure=design(monotone)
    Path('procedure.json').write_text(json.dumps(dict(contexts=procedure,domain='monotone binary update rules')))
    inherited=json.loads(Path('procedure.json').read_text())['contexts']
    selected=validate(inherited)
    repaired=design(rules)
    assert validate(repaired)==[target]
    laws=[[r for r in rules if sum(x!=y for x,y in zip(r,target))%2==s] for s in (0,1)]
    for k in range(4):
        for subset in combinations(range(4),k):
            hist=[Counter(tuple(assay(parent(r),contexts[i]) for i in subset) for r in law) for law in laws]
            assert hist[0]==hist[1]
    print(json.dumps(dict(restricted=inherited,accepted_out_of_16=selected,expanded=repaired,
                          harms=[[sum(sum(x!=y for x,y in zip(r,target))==j for r in law) for j in range(5)] for law in laws]),indent=2))
