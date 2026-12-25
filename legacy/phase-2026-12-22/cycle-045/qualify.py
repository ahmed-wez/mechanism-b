"""Learn a balance instrument, then plan partial observations at a new receiver."""
from collections import Counter
from itertools import product, permutations
from functools import lru_cache
from pathlib import Path
import json


def fixture(a, b):
    # Count loose tokens after opening sealed specimen packs on the return tray.
    return len(['unit'] * 2 * a + ['unit'] * 3 * b)


def learn():
    candidates = list(product(range(1, 5), repeat=2))
    runs = []
    while len(candidates) > 1:
        def predicted(pair, weights):
            return sum(i*j for i,j in zip(pair, weights))
        def rank(pair):
            buckets = Counter(predicted(pair,w) for w in candidates)
            return max(buckets.values()), sum(pair), pair
        pair = min([(1,0),(0,1),(1,1)], key=rank)
        answer = fixture(*pair)
        candidates = [w for w in candidates if predicted(pair,w) == answer]
        runs.append(dict(specimens=pair, loose_units=answer, survivors=len(candidates)))
    return dict(weights=candidates[0], tests=runs)


def cases(n, weights):
    # Store actual delivered units by construction rather than reconstructing
    # them from sensor readings in the evaluation function.
    states = []
    for sent in range(n+1):
        for a,b in product(range(n//weights[0]+1),range(n//weights[1]+1)):
            raw=n-sent-a*weights[0]-b*weights[1]
            if raw>=0:
                states.append(((raw,a,b),sent))
    return states


def evaluate(n, cutoff, deadline, weights):
    hypotheses = cases(n, weights)
    @lru_cache(None)
    def design(ids, fields, remaining, fixed):
        labels={hypotheses[i][1]>=cutoff for i in ids}
        if len(labels)==1:
            return 0,0,('label',labels.pop())
        if not remaining or not fields:
            return len(ids),0,('wait',)
        options=[]
        for field in (fields[:1] if fixed else fields):
            groups={}
            for i in ids:
                groups.setdefault(hypotheses[i][0][field],[]).append(i)
            missed=0
            reads=len(ids)
            children={}
            for value,members in groups.items():
                failures,cost,tree=design(tuple(members),tuple(f for f in fields if f!=field),remaining-1,fixed)
                missed+=failures
                reads+=cost
                children[value]=tree
            options.append((missed,reads,field,children))
        missed,reads,field,children=min(options,key=lambda row:row[:3])
        return missed,reads,('read',field,children)

    ids=tuple(range(len(hypotheses)))
    missed,reads,tree=design(ids,(0,1,2),deadline,False)
    fixed=min(design(ids,order,deadline,True)[:2] for order in permutations(range(3)))
    def run(observed):
        node=tree
        taken=0
        while node[0]=='read':
            taken+=1
            node=node[2][observed[node[1]]]
        return (node[1] if node[0]=='label' else None),taken
    errors=unresolved=measurements=wrong_recipient=0
    for observed, delivered in cases(n,(2,3)):
        decision,taken=run(observed)
        unresolved+=decision is None
        measurements+=taken
        errors+=decision is not None and decision!=(delivered>=cutoff)
        # New outlet takes every delivered unit; aggregate balance is unchanged.
        wrong_recipient+=decision is True
    assert (unresolved,measurements,errors)==(missed,reads,0)
    return dict(states=len(ids),unresolved=missed,reads=reads,
                best_fixed_unresolved=fixed[0],best_fixed_reads=fixed[1],
                false_certificates=errors,diverted_false_certificates=wrong_recipient,
                root_field=tree[1] if tree[0]=='read' else None)


if __name__=='__main__':
    root=Path(__file__).resolve().parent
    record=learn()
    (root/'instrument.json').write_text(json.dumps(record,indent=2)+'\n')
    # New task reads the acquired record, not the fixture or the acquisition trace.
    weights=json.loads((root/'instrument.json').read_text())['weights']
    results={f'{n}/{k}/{d}':evaluate(n,k,d,weights)
             for n,k in ((9,3),(14,5)) for d in (1,2,3)}
    print(json.dumps(results,indent=2))
