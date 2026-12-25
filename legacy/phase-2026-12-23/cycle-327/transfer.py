"""Fresh r-band intervention, preserving disjoint star identities."""
from replay import build,stars,pair_events,trial,summarize
from pathlib import Path
import json
pairs,_=build()
split=len(pairs)//2
lookup={z[1]:z for z in stars(2)}
def change(group):
    out=[]
    for a,b,_ in group:
        if a[1] in lookup and b[1] in lookup:
            x,y=lookup[a[1]],lookup[b[1]]
            ev=pair_events(x[2],y[2])
            if ev:
                out.append((x,y,ev))
    return out
dev,test=change(pairs[:split]),change(pairs[split:])
scores=[summarize([trial(p,j) for p in dev])[0] for j in range(4)]
j=max(range(4),key=scores.__getitem__)
inherited=json.loads(Path('procedure.json').read_text())['method']
rates=[summarize([trial(p,k) for p in test])[0] for k in range(4)]
print(json.dumps(dict(development_pairs=len(dev),test_pairs=len(test),dev_slots=sum(len(p[2]) for p in dev),
                      test_slots=sum(len(p[2]) for p in test),reset_method=j,inherited=inherited,
                      dev_scores=scores,holdout=rates),indent=2))
