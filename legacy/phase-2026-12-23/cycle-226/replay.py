from itertools import combinations,product
from pathlib import Path
import json,numpy as np
from monitor import s,Y,weights,P,rule,play,distance,metric
out={}
for label in ('train','oracle'):
    x=json.loads((P/f'dag_{label}.json').read_text());menu={};i=0
    for d in range(4):
        for inds in combinations(range(8),d):
            for bits in product(range(2),repeat=d):
                state=tuple(zip(inds,bits));actions=range(8) if d==3 else [j for j in range(8) if j not in inds]
                probs={a:x.get(str(i+k),0) for k,a in enumerate(actions)}
                total=sum(probs.values());i+=len(probs)
                if total:menu[state]=[(a,p/total) for a,p in probs.items() if p>0]
    def walk(row,state,prob,z):
        for a,f in menu[state]:
            if len(state)==3:
                z[a]+=prob*f;z[8+a]+=prob*f*row[a]
            else:walk(row,tuple(sorted(state+((a,row[a]),))),prob*f,z)
    out[label]=[]
    for counts in weights:
        z=np.zeros(16);t=z.copy()
        for row,w in zip(s,counts/counts.sum()):
            walk(row,(),w,z);a=play(rule,row);t[a]+=w;t[8+a]+=w*row[a]
        out[label].append(dict(**metric(z),offers_TV=distance(z,t,'offers'),acceptance_gap=distance(z,t,'uptake')))
        if label=='oracle':assert distance(z,t,'both')<1e-8
assert abs(out['oracle'][1]['founder']-168.90243902439022-1100/246)<1e-7
(P/'replay.json').write_text(json.dumps(out,indent=2)+'\n')
print(out)
