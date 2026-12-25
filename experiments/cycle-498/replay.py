"""Compile a five-panel successor and replay each possible measurement transcript separately."""
from itertools import product
from math import prod
from collections import Counter
from fractions import Fraction as F
import json
import numpy as np
from certificate import setup
from gate import root,TABLES
from frontier import raw_laws

def main():
    design=json.loads((root/'designs.json').read_text())['0.8-2']
    sites=design['sites']; n=design['n']
    laws=[[F(int(x),int(sum(w))) for x in w] for w in raw_laws]
    rate=[[sum(w[i] for i,row in enumerate(TABLES)
               if sum(int(row[s])<<j for j,s in enumerate(sites))==v)
           for v in range(4)] for w in laws]
    p,h=setup()
    # Recover false approval rates from H = P - 3 FP.
    labels=[];seen=set()
    for s in range(8):
        if s==3: continue
        for lo,hi in product(range(2),repeat=2):
            signature=tuple(hi if row[s] else lo for row in TABLES)
            if signature not in seen:
                seen.add(signature);labels.append((s,lo,hi))
    def weighted(values,m):
        return sum(x*y for x,y in zip(values,m))
    policy={}
    for seq in product(range(4),repeat=n):
        key=''.join(map(str,sorted(seq)))
        if key in policy:continue
        m=[prod(r[v] for v in seq) for r in rate]
        pairs=[(weighted(a,m),weighted(b,m)) for a,b in zip(p,h)]
        hc=max(range(len(pairs)),key=lambda i:pairs[i][::-1])
        pc=max(range(len(pairs)),key=lambda i:pairs[i])
        policy[key]=[int(np.argmax(m)),labels[hc],labels[pc]]
    child=root/'successor.json'
    child.write_text(json.dumps(dict(sites=sites,n=n,policy=policy))+'\n')
    emitted=json.loads(child.read_text())
    scores=Counter()
    for seq in product(range(4),repeat=emitted['n']):
        report,hplan,pplan=emitted['policy'][''.join(map(str,sorted(seq)))]
        for e,r in enumerate(rate):
            m=prod(r[v] for v in seq)/3
            if not m:continue
            scores['accuracy']+=m*(report==e)
            for name,plan in [('h',hplan),('p',pplan)]:
                k=labels.index(tuple(plan))
                scores[name]+=m*p[k][e]
                scores['fp_'+name]+=m*(p[k][e]-h[k][e])/3
    for k,j in [('accuracy','accuracy'),('h','founder_h'),('p','founder_private'),
                ('fp_h','fp_h'),('fp_p','fp_private')]:
        assert abs(float(scores[k])-design[j])<1e-10
    out=dict(transcripts=4**n,policy_entries=len(policy),
             scores={k:str(v) for k,v in scores.items()})
    (root/'replay.json').write_text(json.dumps(out,indent=2)+'\n')
    print(out)
if __name__=='__main__':
    main()
