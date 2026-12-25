"""Counterexample-triggered ontology expansion in an inherited experiment interpreter."""
from itertools import permutations
from pathlib import Path
from collections import Counter
import json
from organism import X,RULES

def relabel(table,p):
    return tuple(table[sum(((x>>i)&1)<<j for i,j in enumerate(p))] for x in X)

def family(table):
    return sorted({relabel(table,p) for p in permutations(range(4))})

def best_test(pool,allowed):
    def score(x):
        n=sum(v[x] for v in pool)
        return min(n,len(pool)-n)
    return max(allowed,key=score)

def investigate(library,physical,order,repair=True):
    observations={};pool=list(library);contradiction=None
    while len(pool)>1:
        x=best_test(pool,[i for i in X if i not in observations])
        observations[x]=physical[x]
        pool=[t for t in pool if t[x]==observations[x]]
        if not pool:contradiction=x
    inference=len(observations)
    # Validation actions are separate, paid interventions chosen without physical labels.
    for x in order:
        if x in observations or not pool:continue
        observations[x]=physical[x]
        if pool[0][x]!=observations[x]:
            contradiction=x;pool=[];break
    validation=len(observations)-inference
    if not pool and repair:
        for x in X:
            if x not in observations:observations[x]=physical[x]
        acquired=tuple(observations[x] for x in X)
        child=list(dict.fromkeys(list(library)+family(acquired)))
        answer=acquired
    else:child=list(library);answer=pool[0] if pool else None
    return child,dict(inference=inference,validation=validation,total=len(observations),
                      contradiction=contradiction,correct=answer==physical,
                      remaining_unknown=answer is None)

def run():
    library=list(RULES);history=[];children=[]
    # Physical cases are supplied only to the assay service; agent sees individual returned bits.
    for generation,truth in enumerate([tuple(int(bool(x&1) and not x&2) for x in X),
                tuple(int(bool(x&1) and bool(x&2) and not x&4) for x in X)]):
        order=tuple((7*i+3+generation)%16 for i in range(16))
        child,novel=investigate(library,truth,order)
        # Frozen child is executed from its serialized model, with four paid independent check positions.
        image=json.dumps(child);child=[tuple(t) for t in json.loads(image)]
        tests=[t for t in family(truth) if t!=truth]
        testsums={}
        for name,bank,repair in [('inherited',child,False),('parent',library,False),
                                 ('reset_and_repair',library,True)]:
            runs=[investigate(bank,t,order[:4],repair)[1] for t in tests]
            testsums[name]={k:sum(r[k] for r in runs) for k in
                ('correct','remaining_unknown','total','inference','validation')}
        reset_discovery=investigate(list(RULES),truth,order)[1]
        history.append(dict(generation=generation+1,from_scratch=reset_discovery,old=len(library),new=len(child),discovery=novel,
                            unseen=len(tests),transfer=testsums))
        children.append(child);library=child
    return history
if __name__=='__main__':print(json.dumps(run(),indent=2))
