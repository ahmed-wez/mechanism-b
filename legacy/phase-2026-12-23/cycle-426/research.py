"""Synthesize and replay shared-specimen research before a future task is specified."""
from pathlib import Path
from itertools import product,combinations
import json,sys
import numpy as np
here=Path(__file__).resolve().parent
sys.path.insert(0,str(here.parent/'cycle-425'))
from frontier import laws as archive,TABLES
laws=(archive+archive[:,::-1])/2
assert np.allclose(laws@TABLES,.5)
pairs=list(combinations(range(8),2))
match=np.array([laws@(TABLES[:,i]==TABLES[:,j]) for i,j in pairs])
# A service request specifies a withheld site only after commissioning.
# A program chooses one other site and the action after each possible reading.
programs={}
pvals=[];fvals=[]
for t in range(8):
    actions=[(i,a,b) for i in range(8) if i!=t for a,b in product(range(2),repeat=2)]
    programs[t]=actions
    pred=np.array([np.where(TABLES[:,i],b,a) for i,a,b in actions])
    fp=((pred==1)&(TABLES[:,t]==0))@laws.T
    fn=((pred==0)&(TABLES[:,t]==1))@laws.T
    pvals.append(1-fp-fn);fvals.append(fp)
pvals=np.array(pvals);fvals=np.array(fvals)
def leaf(mu,k):
    scores=(pvals-(k-1)*fvals)@mu
    ids=scores.round(13).argmax(axis=1)
    return float(scores[np.arange(8),ids].mean()),{'ids':list(map(int,ids))}
def plan(mu,k,d):
    base,stop=leaf(mu,k)
    if d==0:return base,stop
    winner=(-1,None)
    for j,r in enumerate(match):
        children=[plan(mu*p,k,d-1) for p in (1-r,r)]
        score=sum(v for v,_ in children)
        if score>winner[0]+1e-13:
            winner=score,{'pair':j,'children':[tr for _,tr in children]}
    return winner
def refit(tree,mu,k):
    if 'ids' in tree:return leaf(mu,k)[1]
    j=tree['pair'];r=match[j]
    return {'pair':j,'children':[refit(c,mu*p,k) for c,p in zip(tree['children'],(1-r,r))]}
def replay(tree):
    if 'ids' in tree:
        ix=np.arange(8),tree['ids']
        return np.array([pvals[ix].mean(axis=0),fvals[ix].mean(axis=0)])
    j=tree['pair'];r=match[j]
    return sum(replay(c)*p for c,p in zip(tree['children'],(1-r,r)))
def nonadaptive(mu,k):
    best=(-1,None)
    for i,j in combinations(range(29),2): # translate to unordered pair with repetition
        a,b=i,j-1
        score=sum(leaf(mu*p*q,k)[0] for p in (1-match[a],match[a]) for q in (1-match[b],match[b]))
        if score>best[0]:best=score,(a,b)
    return best
mu=np.ones(3)/3
if __name__=='__main__':
    out={}
    for k in [1,2]:
        for depth in range(3):
            value,tree=plan(mu,k,depth)
            outcome=replay(tree).mean(axis=1)
            assert abs(value-(outcome[0]-(k-1)*outcome[1]))<1e-10
            out[str((k,depth))]=tree
            print(k,depth,'net objective, accuracy, adverse',value,*outcome)
        v,seq=nonadaptive(mu,k)
        print(k,'nonadaptive',v,[pairs[i] for i in seq])
        print(k,'adaptive pairs',pairs[tree['pair']],[pairs[c['pair']] for c in tree['children']])
        for second in (1,2):
            print('cross',k,second,replay(refit(tree,mu,second)).mean(axis=1))
    (here/'controllers.json').write_text(json.dumps(dict(pairs=pairs,programs=programs,trees=out),indent=2)+'\n')
