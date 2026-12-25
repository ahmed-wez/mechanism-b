"""Reproduce with python3 study.py /path/to/sushi3-2016.zip. Emits aggregates only."""
import hashlib
import itertools
import json
import math
import random
import sys
import zipfile
from collections import Counter, defaultdict
from pathlib import Path

ITEMS = (0, 1, 2, 3, 4, 6, 7, 8, 26, 29)
PAIRS = list(itertools.combinations(range(4), 2))

def load(path):
    with zipfile.ZipFile(path) as z:
        def table(name):
            lines = z.read('sushi3-2016/' + name).decode().splitlines()
            return [list(map(int, line.split())) for line in lines]
        a = table('sushi3a.5000.10.order')[1:]
        b = table('sushi3b.5000.10.order')[1:]
        scores = table('sushi3b.5000.10.score')
    assert len(a) == len(b) == len(scores) == 5000
    for i, (x, y, s) in enumerate(zip(a,b,scores)):
        x = [ITEMS[j] for j in x[2:]]
        y = y[2:]
        assert set(x)==set(ITEMS) and set(y)=={j for j,v in enumerate(s) if v>=0}
        yield i,x,y,s

def codebook(rows):
    # A message is one bit. Each of the two unrestricted decoders is a six-bit
    # lookup table giving its response to each possible two-item menu.
    hist=Counter(sum((r.index(a)<r.index(b))<<j for j,(a,b) in enumerate(PAIRS)) for _,r,_,_ in rows)
    def loss(book):
        return sum(n*min((h^word).bit_count() for word in book) for h,n in hist.items())
    return hist,loss

def examples(rows):
    for i,x,y,s in rows:
        pairs=list(itertools.combinations(sorted(set(x)&set(y)),2))
        for a,b in pairs:
            gap=abs(x.index(a)-x.index(b))
            # Before obtaining the fresh score, only past rank distance is available.
            former=x.index(a)<x.index(b)
            margin=(s[a]-s[b])*(1 if former else -1)
            change=(y.index(a)<y.index(b))!=former
            yield i,gap,margin,change,1/len(pairs)

def elicitation(train,test):
    # Learn when to consult ratings, and when a consulted rating warrants an override.
    costs=(0,.025,.05,.1,.2)
    tr=list(examples(train));te=list(examples(test))
    people=len({r[0] for r in te})
    def evaluate(rows,policy,threshold):
        by=defaultdict(lambda:[0.,0.,0.])
        for i,g,m,y,w in rows:
            read=g in policy
            error=(read and m<=threshold)!=y
            for j,v in enumerate((error,read,y)):by[i][j]+=w*v
        return by
    # Sufficient training statistics avoid treating multiple menus as independent people.
    stats=defaultdict(Counter)
    for i,g,m,y,w in tr:stats[g][m,y]+=w
    result=[]
    for cost in costs:
        candidates=[]
        for t in range(-5,1):
            savings={g:sum(w*(float(y)-float((m<=t)!=y)-cost) for (m,y),w in ctr.items())
                     for g,ctr in stats.items()}
            selected=tuple(g for g in sorted(savings) if savings[g]>1e-10)
            candidates.append((sum(savings[g] for g in selected),t,selected))
        _,t,policy=max(candidates)
        by=evaluate(te,policy,t)
        base=sum(v[2] for v in by.values())/people
        loss=sum(v[0] for v in by.values())/people
        rate=sum(v[1] for v in by.values())/people
        gain=[v[2]-v[0]-cost*v[1] for v in by.values()]
        mean=sum(gain)/people
        se=math.sqrt(sum((v-mean)**2 for v in gain)/(people*(people-1)))
        always=evaluate(te,range(1,10),-1)
        result.append(dict(query_cost=cost,threshold=t,gaps=policy,people=people,
                           prior_error=base,query_rate=rate,error=loss,net_gain=mean,
                           respondent_se=se,always_score_error=sum(v[0] for v in always.values())/people))
    discord=sum(w*y for _,_,_,y,w in te)/people
    return dict(eligible_training=len({r[0] for r in tr}),eligible_test=people,
                test_pairs=len(te),discordance=discord,policies=result)

def run(path):
    rows=list(load(path))
    ids=list(range(len(rows)));random.Random(2079).shuffle(ids)
    train=[rows[i] for i in ids[:2500]];test=[rows[i] for i in ids[2500:]]
    hist,trainloss=codebook(train);th,testloss=codebook(test)
    books=[]
    for size in (1,2):
        options=itertools.combinations(range(64),size)
        best=min(options,key=lambda b:(trainloss(b),b))
        books.append(dict(book=best,train_errors=trainloss(best),test_errors=testloss(best),
                          hindsight_optimum=min(testloss(b) for b in itertools.combinations(range(64),size))))
    return dict(source_sha256=hashlib.sha256(Path(path).read_bytes()).hexdigest(),
                complete_ranking_context=dict(items=ITEMS[:4],observed_types=[len(hist),len(th)],
                train_or_test_decisions=6*len(test),books=books),
                changed_context=elicitation(train,test))
if __name__=='__main__': print(json.dumps(run(sys.argv[1]),indent=2))
