"""Fit inventory formulas on observed recipient IDs, then choose new queue trials."""
import itertools,json
from pathlib import Path

def fixture(n,m,removed,k):
    order=list(range(n))
    original=set(order[:m])
    remaining=[i for i in order if i not in removed]
    after=set(remaining[:k])
    return (len(removed),len(original.intersection(removed)),max(0,m-len(after))),len(original-after)

def bench(n,max_removed):
    examples={}
    for b in range(1,max_removed+1):
        for removed in itertools.combinations(range(n),b):
            for m,k in itertools.product(range(n+1),range(n-b+1)):
                key,y=fixture(n,m,removed,k)
                assert key not in examples or examples[key][0]==y
                examples.setdefault(key,(y,(n,m,removed,k)))
    return examples

def combine(op,a,b):
    return {'max':max,'min':min,'+':lambda x,y:x+y}[op](a,b)

def predict(expr,key):
    if isinstance(expr,int):return key[expr]
    op,a,b=expr
    return combine(op,predict(a,key),predict(b,key))

def learn():
    examples=bench(6,3)
    keys=sorted(examples)
    # Generic symmetric expressions over number withdrawn, original winners
    # among them and decrease in fulfilled requests. Deduplicate by behavior.
    levels=[{tuple(k[i] for k in keys):i for i in range(3)}]
    all_rules=dict(levels[0])
    for operators in (1,2):
        stage={}
        for j in range(operators):
            for a,ax in levels[j].items():
                for b,bx in levels[operators-1-j].items():
                    for op in ('+','min','max'):
                        v=tuple(combine(op,x,y) for x,y in zip(a,b))
                        if v not in all_rules and v not in stage: stage[v]=(op,ax,bx)
        all_rules.update(stage)
        levels.append(stage)
    seed=[i for i,k in enumerate(keys) if k[0]==1 and k[2]<=1]
    live=[v for v in all_rules if all(v[i]==examples[keys[i]][0] for i in seed)]
    initial=len(live)
    trials=[]
    while len(live)>1:
        def score(i):
            bins=[v[i] for v in live]
            return max(bins.count(y) for y in set(bins)),sum(keys[i][::2]),keys[i]
        i=min(range(len(keys)),key=score)
        key=keys[i]
        y,setup=examples[key]
        trials.append(dict(fixture=setup,observed=y,before=len(live)))
        live=[v for v in live if v[i]==y]
    expr=all_rules[live[0]]
    path=Path(__file__).with_name('stock-rule.json')
    path.write_text(json.dumps(expr)+'\n')
    inherited=json.loads(path.read_text())
    tests=too_small=extra=unblocked=0
    for b in (2,3,4):
        for removed in itertools.combinations(range(9),b):
            for m,k in itertools.product(range(10),range(10-b)):
                key,y=fixture(9,m,removed,k)
                assert predict(inherited,key)==y
                tests+=1
                b0,r,d=key
                too_small+=int(min(b0,r+d)<y)
                extra+=r+d-y
                unblocked+=int(y<=2<r+d)
    return dict(candidate_behaviors=len(all_rules),seed_behaviors_remaining=initial,
                active_trials=trials,rule=expr,capped_understock=too_small,
                additive_extra_units=extra,two_unit_trials_recovered=unblocked,fresh_nine_site_cases=tests)

if __name__=='__main__':print(json.dumps(learn(),indent=2))
