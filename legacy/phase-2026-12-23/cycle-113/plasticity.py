"""Fit an inherited two-stage experimental update rule from actual randomized intervention returns."""
from collections import Counter,defaultdict
from itertools import product
from fractions import Fraction as F
import json,random

A=(-2,-1,0,1,2); MODES=(-2,0,2); PRIOR=(1,1,4)
def operate(theta,k,target):
    return 16-(k-theta)**2,(k-target)**2

def experiments(seed,count):
    rng=random.Random(seed);rows=[]
    for _ in range(count):
        theta=rng.choices(MODES,weights=PRIOR)[0]
        k,l=rng.choice(A),rng.choice(A);m=rng.choice((-2,2))
        r,h=operate(theta,k,2);s,j=operate(theta,l,m)
        # Neither the latent mode nor unexecuted outcomes are returned to the learner.
        rows.append((k,r,h,m,l,s,j))
    return rows

def choose(vals):
    return max(A,key=lambda a:(vals[a],-abs(a),-a))

def fit(rows,w):
    training=rows[:len(rows)//2];validation=rows[len(rows)//2:]
    returns=defaultdict(lambda:defaultdict(list))
    for k,r,h,m,l,s,j in training:returns[k,r,m][l].append(s-w*j)
    head={}
    for history,groups in returns.items():
        if any(not groups[a] for a in A):continue
        head[history]=choose({a:F(sum(groups[a]),len(groups[a])) for a in A})
    scores=defaultdict(list)
    # Independent logged rollouts with uniformly randomized second actions.
    # Use the conditional mean for the matched action rather than reusing a fitted target.
    for k in A:
        byhist=defaultdict(list)
        for first,r,h,m,l,s,j in validation:
            if first!=k:continue
            key=k,r,m
            if l==head.get(key,0):byhist[key].append(s-w*j)
        for first,r,h,m,l,s,j in validation:
            if first==k:
                v=byhist[first,r,m];scores[k].append(F(r-w*h)+F(sum(v),len(v)) if v else F(r-w*h))
    initial=choose({a:sum(v)/len(v) for a,v in scores.items()})
    return dict(first=initial,updates=[[list(key),v] for key,v in sorted(head.items())])

def restore(image):
    return image['first'],{tuple(h):v for h,v in image['updates']}

def evaluate(image,prior=PRIOR,override=None,target_pair=(-2,2)):
    first,head=restore(image);cash=loss=errors=0;n=0
    for theta,m in product(MODES,target_pair):
        p=prior[MODES.index(theta)]
        k=first;r,h=operate(theta,k,2)
        if override=='frozen':l=k
        else:l=head.get((k,r,m),0)
        s,j=operate(theta,l,m)
        n+=p;cash+=p*(r+s);loss+=p*(h+j);errors+=p*int((k,r,m) not in head)
    return dict(cash=F(cash,n),loss=F(loss,n),missing=F(errors,n))

def oracle(w,prior=PRIOR,first_only=False):
    head={};scores={}
    for k in A:
        totals=0
        for m in (-2,2):
            groups=defaultdict(list)
            for theta,p in zip(MODES,prior):
                r,h=operate(theta,k,2)
                groups[r].append((theta,p))
            for r,states in groups.items():
                vals={l:sum(p*(operate(t,l,m)[0]-w*operate(t,l,m)[1]) for t,p in states) for l in A}
                l=choose(vals);head[k,r,m]=l
                totals+=vals[l]+sum(p*(r-w*(k-2)**2) for _,p in states)
        if first_only:totals=sum(p*(operate(t,k,2)[0]-w*operate(t,k,2)[1]) for t,p in zip(MODES,prior))
        scores[k]=totals
    return dict(first=choose(scores),updates=[[list(h),v] for h,v in sorted(head.items())])

def distill(teacher,cases):
    # Clone from teacher interventions: first action, then reset/execute once per history.
    k,head=restore(teacher)
    return dict(first=k,updates=[[list(h),head[h]] for h in sorted(cases)])

def run():
    output=[]
    for seed in (17,29,43,71):
        tape=experiments(seed,6000);cash=fit(tape,0);human=fit(tape,1)
        k,hh=restore(human);_,ch=restore(cash)
        histories={(k,operate(t,k,2)[0],m) for t,m in product(MODES,(-2,2))}
        full=distill(human,histories)
        cash_copy=dict(first=k,updates=cash['updates'])
        assert evaluate(full)==evaluate(human)
        variants=dict(cash=cash,human=human,copy_with_private_update=cash_copy,
                      full_rule_clone=full,private_oracle=oracle(0),human_oracle=oracle(1),
                      private_myopic=oracle(0,first_only=True))
        output.append(dict(seed=seed,first={n:a['first'] for n,a in variants.items()},
           on_intervention_disagreements=sum(hh[h]!=ch[h] for h in histories),
           teacher_history_queries=len(histories),results={n:evaluate(a) for n,a in variants.items()},
           actor_only_clone=evaluate(human,override='frozen')))
    return output
if __name__=='__main__':print(json.dumps(run(),indent=2,default=str))
