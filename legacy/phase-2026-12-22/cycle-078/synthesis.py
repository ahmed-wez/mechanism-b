"""Learn a counterfactual qualification and transport a compiled release method to new mounts."""
from itertools import permutations,combinations,product
from fractions import Fraction as F
from collections import Counter
from pathlib import Path
import ast
import json
from adapter import PROGRAM,metrics
from discovery import observe,pairings
MOUNTS=tuple(permutations(range(4)))
H=tuple(pairings((0,1,2,3)))
def probe(mount,state,partner):
    # Commissioning stand fixes the common configuration before production.
    # Drive an external port, then read the response at external port zero.
    return observe(H[state],(mount[partner],),mount[0])==-1
def train():
    # Screen every other lexicographic mount. Withhold the intervening mounts for transfer.
    fit=MOUNTS[::2];labels={s:metrics(s,0) for s in fit}
    unsafe={leaf for v in labels.values() for leaf in v['unsafe_leaves']}
    assert len(unsafe)==1
    leaf=ast.literal_eval(next(iter(unsafe)))
    prefixes=[','.join(map(str,leaf[:k])) for k in range(2,len(leaf))]
    cut=next(key for key in reversed(prefixes) if PROGRAM.get(key,[])[:2]==['read',1])
    # Which intervention agrees with the observed safety labels?
    assays=[(h,j) for h,j in product(range(2),range(1,4))
            if all(probe(s,h,j)==(not v['joint']) for s,v in labels.items())]
    assert assays==[(1,2)]
    assert PROGRAM[cut]==['read',1,assays[0][1]]
    return dict(state=assays[0][0],port=assays[0][1],cut=cut,training_mounts=len(fit))
def adapt(mount,method):
    old=method['port']
    alternatives=[old]+[j for j in (1,2,3) if j!=old]
    for t,j in enumerate(alternatives):
        if t==2 or probe(mount,method['state'],j):break
    policy=dict(PROGRAM)
    policy[method['cut']]=['read',1,j]
    return policy,min(t+1,2),j
def run():
    method=train();path=Path(__file__).with_name('qualification.json')
    path.write_text(json.dumps(method,indent=2)+'\n');method=json.loads(path.read_text())
    full_law=[];safe=[];tests=0;losses=F(0);fallback=F(0);holdout=0
    for i,s in enumerate(MOUNTS):
        old=metrics(s,0)
        if not old['joint']:safe.append(s)
        qualification=probe(s,method['state'],method['port'])
        assert qualification==(not old['joint'])
        if all(probe(s,h,j)==probe(MOUNTS[0],h,j) for h,j in product(range(2),range(1,4))):
            full_law.append(s)
        p,num,j=adapt(s,method)
        r=metrics(s,0,p);assert r['joint']==0
        tests+=num;losses+=r['errors'];fallback+=r['extra'];holdout+=i%2
    counts=[]
    for width in range(1,5):
        jobs=unchanged=basic=exact=passive=0
        for ports in combinations(range(4),width):
            for pins in permutations(range(4),width):
                fits=lambda s:tuple(s[j] for j in ports)==pins
                jobs+=1;unchanged+=fits(MOUNTS[0]);basic+=any(fits(s) for s in safe)
                exact+=any(fits(s) for s in full_law);passive+=any(fits(s) for s in MOUNTS)
        counts.append(dict(specified_ports=width,distinct_jobs=jobs,freeze=unchanged,
                           preserve_both_pairings=exact,preserve_joint_only=basic,
                           qualified_branch_repair=passive))
    return dict(method=method,holdout_mounts=holdout,unchanged_law=len(full_law),safe_without_repair=len(safe),
                qualified=len(MOUNTS),mean_assays=F(tests,24),mean_errors=losses/24,mean_overflow=fallback/24,jobs=counts)
if __name__=='__main__':print(json.dumps(run(),indent=2,default=str))
