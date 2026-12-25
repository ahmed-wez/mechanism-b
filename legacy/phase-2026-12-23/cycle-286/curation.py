"""Separate custody of the scientific record from beneficiary decision authority."""
from collections import Counter
from fractions import Fraction
from itertools import combinations_with_replacement
from pathlib import Path
import json,sys
import numpy as np
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'cycle-284'))
from selection import Scientist, commission, assay, exact_physical_weights
W=np.arange(256);pop=np.array([w.bit_count() for w in range(256)])
def build(parent,omit):
    child,_=parent.build()
    for w in omit:
        child.archive[w]-=1
        if child.archive[w]==0:del child.archive[w]
    return child.build()
def evaluate(child,laws):
    t=child.design()
    paths=[assay(t,w) for w in range(256)]
    pred,mask=np.array(paths).T
    err=pop[pred^W]
    result={}
    for name,w in laws.items():
        D=int(w.sum())
        # One ordinary cue, two complemented cues. All three use the child's
        # learned mandate. The private founder cannot change the action.
        pol=[]
        for cue in range(3):
            child.revise(cue);pol.append(child.mandate)
        assert pol==[0,1,1]
        zero=sum(8-pop[pred^(255*f)] for f in pol)
        cash=3*(20*(8-err)-3*pop[mask])+5*zero
        fail=int(w@(err>2))
        value=Fraction(int(w@cash),60*fail) if fail else float('inf')
        result[name]={'lifetime':str(value),'errors':str(Fraction(int(w@err),D)),
                      'renew':str(Fraction(D-fail,D)),'mean_reads':str(Fraction(int(w@pop[mask]),D))}
    return result
def run():
    parent=Scientist()
    for phase in range(2):
        commission(parent,phase,17001+phase)
        parent,_=parent.build()
    original,_=parent.build()
    laws={'fit':np.array([1+256*parent.archive.get(w,0) for w in range(256)]),'deploy':exact_physical_weights()}
    items=sorted(parent.archive)
    rows=[]
    for k in range(3):
        for omit in combinations_with_replacement(items,k):
            if any(n>parent.archive[w] for w,n in Counter(omit).items()):continue
            child,size=build(parent,omit)
            rows.append(dict(omit=omit,bytes=size,**evaluate(child,laws)))
    def get(r,k):return Fraction(r['fit'][k])
    # Tie break by smaller omission, then lexicographic order.
    winners={}
    for k in (0,1,2):
        pool=[r for r in rows if len(r['omit'])<=k]
        winners[k]={'founder':max(pool,key=lambda r:get(r,'lifetime')),
                    'beneficiary':min(pool,key=lambda r:get(r,'errors'))}
    updates=[]
    for role,r in [('intact',rows[0]),*winners[2].items()]:
        for phase in (0,2):
            for seed in range(28601,28609):
                child,_=build(parent,r['omit'])
                work=commission(child,phase,seed)
                child,size=child.build()
                updates.append(dict(role=role,phase=phase,seed=seed,reads=work['reads'],size=size,
                                    new_maps=work['discovered'],**evaluate(child,laws)))
    assert parent==original
    return dict(rows=rows,winners=winners,updates=updates)
if __name__=='__main__':
    result=run()
    (HERE/'results.json').write_text(json.dumps(result,indent=2)+'\n')
    for k,roles in result['winners'].items():
        for role,r in roles.items():
            print(k,role,r['omit'],r['bytes'],[[round(float(Fraction(r[src][key])),4) for key in ('lifetime','errors','renew')] for src in ('fit','deploy')])
    print(len(result['rows']))
