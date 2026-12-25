"""Exhaust all deterministic sender partitions; receiver learns one output per cell."""
import json,sys
from pathlib import Path
from itertools import product
from collections import Counter
here=Path(__file__).resolve().parent
sys.path.insert(0,str(here.parent/'cycle-394'))
from compiler import events,binvalue
from packing import execute

def observations(period):
    data=Counter()
    for q,a,c,b,n in events:
        if q.startswith(period) and c in ('M','S'):
            data[4*int(c=='M')+binvalue(a),binvalue(b)]+=n
    return data
def rule(x,y):
    return execute(bytes.fromhex('802508'),4*x+y,'typed')
def partitions(n):
    def extend(seq):
        if len(seq)==n:
            yield seq
            return
        for color in range(max(seq)+2):
            yield from extend(seq+(color,))
    yield from extend((0,))

def frontier(data,reverse):
    n=4 if reverse else 8
    def fit(weights,p):
        counts=Counter()
        for (x,y),w in weights.items():
            cell=(p[y],x) if reverse else (p[x],y)
            counts[cell,rule(x,y)]+=w
        return {c:int(counts[c,1]>counts[c,0]) for c,_ in counts}
    def error(weights,p,policy):
        return sum(w for (x,y),w in weights.items()
                   if rule(x,y)!=policy.get((p[y],x) if reverse else (p[x],y),0))
    held=observations('1999')
    records={}
    for p in partitions(n):
        policy=fit(data,p)
        k=1+max(p)
        loss=error(data,p,policy)
        if k not in records or loss<records[k][0]:
            records[k]=(loss,p,error(held,p,policy))
    return {str(k):{'fit_errors':v[0],'code':v[1],'replay_errors':v[2]} for k,v in records.items()}

if __name__=='__main__':
    full={c:1 for c in product(range(8),range(4))}
    train=observations('1996-Q3')
    held=observations('1999')
    result={'commission':sum(train.values()),'late':sum(held.values())}
    for name,sample in [('commission',train),('domain',full),('late_oracle',held)]:
        result[name+'_frontiers']={side:frontier(sample,side=='candidate') for side in ('anchor','candidate')}
    # Independent full-domain lower bound: distinct rows must have distinct messages.
    for rev,key in [(False,'anchor'),(True,'candidate')]:
        signatures={tuple(rule(j,i) if rev else rule(i,j) for j in range(8 if rev else 4))
                    for i in range(4 if rev else 8)}
        k=min(int(k) for k,v in result['domain_frontiers'][key].items() if v['fit_errors']==0)
        assert k==len(signatures)
    print(json.dumps(result,indent=2))
