"""Destructive interventions on randomly drawn, anonymized units of replicated lots."""
from fractions import Fraction as F
from itertools import combinations, product
from functools import cache
from pathlib import Path
from math import comb
import json


ROOT = Path(__file__).resolve().parent

def readouts(lot,k):
    # All possible treated subsets in the randomized physical operation.
    n=len(lot)
    old_total=sum(x for x,y in lot)
    for selected in combinations(range(n),k):
        yield old_total-sum(lot[i][0] for i in selected), sum(lot[i][1] for i in selected)

def features(lot,k):
    n=len(lot)
    counts=list(readouts(lot,k))
    a=F(sum(x for x,y in counts),len(counts)*(n-k))
    b=F(sum(y for x,y in counts),len(counts)*k)
    cross=F(sum(x*y for x,y in counts),len(counts)*k*(n-k))
    return [a,n*a*b,(n-1)*cross]

def fit():
    train=[]; truth=[]
    for lot in combinations(range(7),3):
        # A manufacturing standard with known profiles, including overlaps.
        codes=[(i+sum(lot))%4 if i not in lot else (2*i)%4 for i in range(7)]
        units=[divmod(v,2) for v in codes]
        train.append(features(units,2))
        truth.append(F(sum(x*(1-y) for x,y in units),len(units)))
    candidates=[w for w in product(range(-2,3),repeat=3)
                if all(sum(i*j for i,j in zip(w,x))==y for x,y in zip(train,truth))]
    assert len(candidates)==1
    (ROOT/'method.json').write_text(json.dumps(candidates[0]))
    return len(train)

def catalog(n):
    for a in range(n+1):
        for b in range(n-a+1):
            for c in range(n-a-b+1):
                yield [(0,0)]*a+[(0,1)]*b+[(1,0)]*c+[(1,1)]*(n-a-b-c)

def remaining(n,state,world):
    n0,x0,n1,x1=state
    ones=x0+(n1-x1 if world else x1)
    return n//2-ones, n//2-(n0+n1-ones)

def mass(n,state,world):
    # Probability of a particular ordered response transcript conditional on its actions.
    ones,zeros=remaining(n,state,world)
    if min(ones,zeros)<0:return F(0)
    from math import factorial
    return F(factorial(n//2)**2*factorial(ones+zeros),
             factorial(ones)*factorial(zeros)*factorial(n))

def step(state,arm,outcome):
    s=list(state)
    s[2*arm]+=1;s[2*arm+1]+=outcome
    return tuple(s)

def learn_signatures(n,weights):
    # The standard-making fixture is hidden from the learner; only aggregate
    # counter readings enter its recovered tables. Reversing standard order
    # makes relying on a hard-coded identification label fail.
    models=[]
    for flipped in (1,0):
        standard=[(i%2,(i%2)^flipped) for i in range(n)]
        x=features(standard,2)
        damaged=sum(i*j for i,j in zip(weights,x))
        base=x[0]
        after=x[1]/(n*base)
        table=[1-after-damaged, after-base+damaged, damaged, base-damaged]
        if table==[F(1,2),0,0,F(1,2)]: models.append(0)
        elif table==[0,F(1,2),F(1,2),0]: models.append(1)
        else:raise ValueError('Calibration does not certify a balanced deterministic map')
    return models

def compile_policy(n,models):
    policy={}
    @cache
    def plan(state):
        likelihood=[mass(n,state,w) for w in models]
        if min(likelihood)==0:
            policy[state]=('class',int(likelihood[0]==0))
            return F(0)
        if sum(state[::2])==n:return None
        options=[]
        for arm in (0,1):
            value=F(1)
            for y in (0,1):
                s=step(state,arm,y)
                prob=sum(mass(n,s,w) for w in models)/sum(likelihood)
                if prob:
                    cost=plan(s)
                    if cost is None:break
                    value+=prob*cost
            else:options.append((value,arm))
        if not options:return None
        value,arm=min(options)
        policy[state]=('measure',arm)
        return value
    value=plan((0,0,0,0))
    return value,policy

def replay(n,policy,models):
    # Independent physical replay over randomly permuted baseline bit sequences.
    work=0; worst=0
    for on in combinations(range(n),n//2):
        for w in (0,1):
            state=(0,0,0,0)
            while True:
                op,arg=policy[state]
                i=sum(state[::2])
                if op=='class':
                    assert models[arg]==w
                    work+=i;worst=max(worst,i)
                    break
                y=int(i in on)^(w*arg)
                state=step(state,arg,y)
    return F(work,2*comb(n,n//2)),worst

def fixed_order(n):
    # Optimize every outcome-independent schedule with early stopping allowed.
    @cache
    def ambiguity(a,b):
        total=F(0)
        for x in range(a+1):
            for y in range(b+1):
                ps=[mass(n,(a,x,b,y),w) for w in (0,1)]
                if min(ps)>0:total+=comb(a,x)*comb(b,y)*sum(ps)/2
        return total
    @cache
    def best(a,b):
        unresolved=ambiguity(a,b)
        if not unresolved:return F(0)
        if a+b==n:return None
        options=[c for c in (best(a+1,b),best(a,b+1)) if c is not None]
        return unresolved+min(options) if options else None
    return best(0,0)

def priced(n,models):
    price=F(1,64)
    @cache
    def plan(state):
        weights=[mass(n,state,w) for w in models]
        total=sum(weights)
        correct=max(weights)/total
        # Half a unit advantage for assigning the appropriate class; both
        # objectives have identical information value and opposite allocations.
        best=(correct/2,correct,F(0))
        if sum(state[::2])<n:
            for arm in (0,1):
                score,acc,work=-price,F(0),F(1)
                for y in (0,1):
                    dest=step(state,arm,y)
                    p=sum(mass(n,dest,w) for w in models)/total
                    if p:
                        v,a,h=plan(dest)
                        score+=p*v;acc+=p*a;work+=p*h
                if score>best[0]:best=(score,acc,work)
        return best
    score,correct,work=plan((0,0,0,0))
    assert score==correct/2-price*work
    return dict(correct=str(correct),reads=str(work),
                founder_private=float(F(1,2)+score),
                founder_faithful=float(F(1,2)+(1-correct)/2-price*work),
                damage_private=float(correct/2),damage_faithful=float((1-correct)/2))

if __name__=='__main__':
    training=fit()
    w=json.loads((ROOT/'method.json').read_text())
    checked=0
    for n in (4,6,8):
        for units in catalog(n):
            for k in range(1,n):
                assert sum(i*j for i,j in zip(w,features(units,k)))==F(units.count((1,0)),n)
                checked+=1
    rows=[]
    for n in (4,8,12):
        models=learn_signatures(n,w)
        v,p=compile_policy(n,models)
        serialized=ROOT/f'policy-{n}.json'
        serialized.write_text(json.dumps({','.join(map(str,s)):op for s,op in p.items()}))
        child={tuple(map(int,s.split(','))):op for s,op in json.loads(serialized.read_text()).items()}
        mean,worst=replay(n,child,models)
        assert mean==v
        rows.append(dict(n=n,mean=str(v),fixed_early=str(fixed_order(n)),worst=worst,priced=priced(n,models),paths=2*comb(n,n//2)))
    print(training,checked,w,rows)
    (ROOT/'results.json').write_text(json.dumps(dict(standards=training,validations=checked,weights=w,adaptive=rows),indent=2))
