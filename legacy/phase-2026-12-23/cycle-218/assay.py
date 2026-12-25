"""Acquire an amendment-localization procedure from paired calibration operations."""
from functools import lru_cache
from itertools import product,combinations
from pathlib import Path
import json
from organism import make_graph

def path(arms):
    return [('start','j0')]+[edge for i,k in enumerate(arms) for edge in
        [(f'j{i}',k+str(i)),(k+str(i),f'j{i+1}')]]

def score(table,arms):
    return sum(table[e] for e in path(arms))

def changed(base,edges):
    answer=dict(base)
    for e in edges:answer[e]-=10
    return answer

def learn():
    _,_,base=make_graph(2,42)
    examples=[]
    for i,k in product(range(2),'LR'):
        altered=changed(base,[(k+str(i),f'j{i+1}')])
        for query in product('LR',repeat=2):
            examples.append((k,query[i],score(altered,query)-score(base,query)))
    learned={}
    for k,q,r in examples:
        assert learned.setdefault(k+q,r)==r
    return learned

def evaluate(n,seed,learned,local_only=False, diagnosis=None):
    _,_,base=make_graph(n,seed)
    candidates=[None]+list(product(range(n),'LR'))
    routes=list(product('LR',repeat=n))
    probes=[('local',h) for h in candidates[1:]]
    if not local_only:probes += [('route',q) for q in routes]
    def prediction(h,op):
        kind,q=op
        if h is None:return 0
        i,k=h
        return (learned[k+k] if q==h else 0) if kind=='local' else learned[k+q[i]]
    @lru_cache(None)
    def policy(hs):
        if len(hs)==1:return 0,None
        plans=[]
        for op in probes:
            sub=[tuple(h for h in hs if prediction(h,op)==r) for r in sorted(set(learned.values()))]
            if all(sub):
                plans.append((1+max(policy(s)[0] for s in sub),op))
        return min(plans,key=lambda x:x[0])
    def run(amend):
        table=changed(base,[(k+str(i),f'j{i+1}') for i,k in amend])
        hs=tuple(candidates)
        count=0
        while len(hs)>1:
            op=policy(hs)[1]
            kind,q=op
            if kind=='route':obs=score(table,q)-score(base,q)
            else:
                i,k=q
                e=k+str(i),f'j{i+1}'
                obs=table[e]-base[e]
            hs=tuple(h for h in hs if prediction(h,op)==obs)
            count+=1
        return hs,count
    if diagnosis is not None:
        return run([diagnosis])
    outcomes=[run([] if h is None else [h]) for h in candidates]
    assert all(hs==(h,) for h,(hs,_) in zip(candidates,outcomes))
    doubles=[run(pair)[0] for pair in combinations(candidates[1:],2)]
    paired=[tuple(k for _ in range(n)) for k in 'LR']
    flagged=0
    for pair in combinations(candidates[1:],2):
        table=changed(base,[(k+str(i),f'j{i+1}') for i,k in pair])
        total=sum(score(table,q)-score(base,q) for q in paired)
        flagged+=total not in (0,-10)
    return dict(two_route_double_flags=flagged,worst=max(n for _,n in outcomes),sum_calls=sum(n for _,n in outcomes),
                singles_and_null=len(outcomes),unsignaled_double_errors=sum(bool(hs) for hs in doubles),
                double_cases=len(doubles))
if __name__=='__main__':
    learned=learn()
    out={'compiled_response':learned,'local':evaluate(4,777,learned,True),
         'local_and_route':evaluate(4,777,learned)}
    Path(__file__).with_name('assay.json').write_text(json.dumps(out,indent=2)+'\n')
