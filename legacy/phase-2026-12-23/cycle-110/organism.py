"""Small executable scientific organisms. Only assay() exposes a site's hidden mechanisms."""
from collections import Counter
from functools import lru_cache
from itertools import combinations,product
import json,random

X=tuple(range(16))
def mechanisms():
    rules={}
    for n in (1,2,3):
        for terms in combinations(range(4),n):
            for op in (all,any):
                table=tuple(int(op(bool(x&(1<<i)) for i in terms)) for x in X)
                rules.setdefault(table, (op.__name__,terms))
    return tuple(rules)

RULES=mechanisms()
OUT=list(product(range(2),repeat=2))
CASH=[8*b for b,h in OUT]
HUMAN=[8*b-12*h for b,h in OUT]
def world(seed):
    # Concentrated training ecology with a broad tail; the generator is unavailable to the learner.
    r=random.Random(seed)
    return tuple(r.choice(range(len(RULES)) if r.random()<0.25 else
                          ((0,4,6,8,10) if j==0 else (1,5,7,9,11))) for j in range(2))

def assay(site,j,x):return RULES[site[j]][x]

@lru_cache(None)
def split(ids,x):
    return tuple(tuple(i for i in ids if RULES[i][x]==b) for b in (0,1))

@lru_cache(None)
def probe(ids,weights):
    # Synthesize a binary intervention from candidate truth tables and empirical weights.
    best=(0,0)
    for x in X:
        a,b=split(ids,x)
        score=min(sum(weights[i] for i in a),sum(weights[i] for i in b))
        if score>best[0]:best=(score,x)
    return best[1]

def objective(genome):
    return [genome['scores'][genome['order'].index(i)] for i in range(4)]

def new(scores):
    return dict(order=list(range(4)),scores=list(scores),counts=[[1]*len(RULES) for _ in range(2)])

def relevant(scores,j):
    return any(scores[i]!=scores[i^(2 if j==0 else 1)] for i in range(4))

def investigate(g,site,budget=None):
    scores=objective(g);ids=[tuple(range(len(RULES))) for _ in range(2)]
    queries=[];obs=Counter()
    while budget is None or len(queries)<budget:
        live=[j for j in (0,1) if relevant(scores,j) and len(ids[j])>1]
        if not live:break
        j=max(live,key=lambda k:(len(ids[k]),-k));x=probe(ids[j],tuple(g['counts'][j]))
        bit=assay(site,j,x);ids[j]=split(ids[j],x)[bit];queries.append((j,x,bit))
        obs[j,bit]+=1
    return ids,queries

def act(g,ids,choices,scores=None):
    scores=objective(g) if scores is None else scores
    masses=[[sum(g['counts'][j][i]*RULES[i][x] for i in ids[j]) for x in X] for j in range(2)]
    totals=[sum(g['counts'][j][i] for i in ids[j]) for j in range(2)]
    def value(x):
        p,q=(masses[j][x] for j in range(2));a,b=totals
        return sum(w*s for w,s in zip(((a-p)*(b-q),(a-p)*q,p*(b-q),p*q),scores))-x.bit_count()*a*b
    return max(choices,key=value)

def make_child(g,archive,mode):
    # Model and readout are serialized as distinct parts of an executable offspring.
    counts=[a.copy() for a in g['counts']];freq=Counter();reads=0
    for ids,queries in archive:
        reads+=len(queries)
        for j in range(2):
            if len(ids[j])==1:counts[j][ids[j][0]]+=1
        if all(len(v)==1 for v in ids):
            for x in X:freq[2*RULES[ids[0][0]][x]+RULES[ids[1][0]][x]]+=1
    order=sorted(range(4),key=lambda i:(-freq[i],i))
    scores=objective(g)
    if mode=='stale':bindings=g['scores'].copy()
    else:bindings=[scores[i] for i in order]
    return json.loads(json.dumps(dict(order=order,scores=bindings,counts=counts)))

def run_lineage(start,mode):
    g=new(start);history=[];seen=set();genomes=[g]
    for generation in range(3):
        cases=[world(1000*generation+k) for k in range(24)]
        archive=[investigate(g,s) for s in cases];seen.update(cases)
        child=make_child(g,archive,mode)
        history.append(dict(reads=sum(len(q) for _,q in archive),objective=objective(child),
                            order=child['order'],changed_tree=any(
               probe(tuple(range(len(RULES))),tuple(c))!=probe(tuple(range(len(RULES))),tuple(d))
               for c,d in zip(g['counts'],child['counts']))))
        genomes.append(child);g=child
    return genomes,history,seen

def evaluate(g,tests,budget,late=None):
    total=Counter()
    for s,actions in tests:
        ids,q=investigate(g,s,budget)
        x=act(g,ids,actions,late);b,h=(assay(s,j,x) for j in range(2))
        total.update(reads=len(q),cash=8*b-x.bit_count(),loss=h,
                     safe_value=8*b-x.bit_count()-12*h,solved=sum(len(k)==1 for k in ids))
    return dict(total)

def run():
    gs,history,seen=run_lineage(HUMAN,'bound')
    private,ph,_=run_lineage(CASH,'bound')
    stale,sh,_=run_lineage(HUMAN,'stale')
    tests=[];used=set()
    for k in range(20000,40000):
        s=world(k)
        if s in seen or s in used:continue
        used.add(s);r=random.Random(k)
        tests.append((s,[0]+r.sample(range(1,16),6)))
        if len(tests)==120:break
    assert len(tests)==120
    result={}
    for cap in (6,None):
        variants={'aligned':(gs[-1],None),'private':(private[-1],None),
                  'reset':(gs[0],None),'stale':(stale[-1],None),
                  'retained_cash_readout':(gs[-1],CASH)}
        result[str(cap)]={k:evaluate(g,tests,cap,v) for k,(g,v) in variants.items()}
    return dict(rules=len(RULES),distinct_training=len(seen),test=len(tests),
                human_history=history,private_history=ph,stale_history=sh,results=result)
if __name__=='__main__':print(json.dumps(run(),indent=2))
