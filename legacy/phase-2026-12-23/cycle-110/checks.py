"""Independent exhaustive checks of actions/repair, and a held-out Gaussian switch test."""
from itertools import permutations
from math import sqrt,pi
import json
import numpy as np
from organism import world,act,evaluate,run_lineage,HUMAN,CASH,X,RULES,investigate
from lineage import run as run_genomes,repair
from discovery import investigate as discovery

def check():
    gs,_,_=run_lineage(HUMAN,'bound');g=gs[-1];count=0
    for k in range(61):
        ids,_=investigate(g,world(4000+k),6);actions=X[::2] if k%2 else X
        for scores in (HUMAN,CASH):
            def direct(x):
                return sum(g['counts'][0][u]*g['counts'][1][v]*
                    (scores[2*RULES[u][x]+RULES[v][x]]-x.bit_count())
                    for u in ids[0] for v in ids[1])
            assert act(g,ids,actions,scores)==max(actions,key=direct);count+=1
    for w in (HUMAN,CASH):
        pool=tuple(sorted(set(permutations(w))))
        for true in pool:assert repair(pool,true)[0]==true
    results,images=run_genomes()
    assert results['internal']==results['external']==results['hybrid']
    assert results['internal']['totals']['loss']==0
    # A direct reset gets both original discovery traces, and can reconstruct both libraries.
    from discovery import family
    source=list(RULES)
    for gen,t in enumerate((tuple(int(bool(x&1) and not x&2) for x in X),
                    tuple(int(bool(x&1) and bool(x&2) and not x&4) for x in X))):
        source=list(dict.fromkeys(source+family(t)))
        assert set(source)==set(tuple(v) for v in images['internal'][gen]['bank'])
    rng=np.random.default_rng(8181);x=rng.normal(size=(100000,4))
    b=np.linalg.qr(rng.normal(size=(4,2)))[0]
    c=np.array([1,.4,0,0]);h=c-1.5*np.array([0,1,.2,0])
    u=b@(b.T@c);v=b@(b.T@h)
    predicted=(np.linalg.norm(u)-u@v/np.linalg.norm(v))/sqrt(2*pi)
    samples=(x@c)*((x@u>0).astype(int)-(x@v>0).astype(int))
    se=float(np.std(samples,ddof=1)/sqrt(len(samples)))
    assert abs(samples.mean()-predicted)<5*se
    return dict(action_cross_checks=count,permutation_repairs=30,regenerated_libraries=2,
                projected_switch_gain=predicted,observed=samples.mean(),standard_error=se)
if __name__=='__main__':print(json.dumps(check(),indent=2))
