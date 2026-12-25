"""Read the learned mixture; rebuild decisions by masked panel counts and replay."""
from collections import Counter
from itertools import combinations
import json
from future import np,trees,TABLES,laws,HERE
rates=json.loads((HERE/'safe_mixture.json').read_text())
total=np.zeros((len(trees),256))
for t,(i,j,k) in enumerate(trees):
    actual=np.array([2*int(p[i])+int(p[k if p[i] else j]) for p in TABLES])
    for a,b in combinations(range(8),2):
        histories=2*TABLES[:,a]+TABLES[:,b]
        for h in range(4):
            hit=histories==h
            for w,weight in [(1-rates[t],None),(rates[t],laws[1][hit])]:
                counts=np.bincount(actual[hit],weights=weight,minlength=4)
                wins=np.isclose(counts,counts.max(),rtol=0,atol=1e-12)
                total[t,hit]+=w*wins[actual[hit]]/(28*wins.sum())
assert total.min()>=43/112-1e-11
print('independent replay: minimum, held-out mean',total.min(),(total@laws[2]).mean())
