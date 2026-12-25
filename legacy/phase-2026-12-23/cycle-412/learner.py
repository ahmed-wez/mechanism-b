"""Local synthetic commissioning and successor replay."""
from collections import deque
from functools import lru_cache
from itertools import product
import json
from pathlib import Path

here = Path(__file__).resolve().parent
tags = (5,2,7,0,6,3,1,4)  # arbitrary fixture handles, unavailable in service
actions = 'LR'
human = (2,2,-1,-1,1,1,-3,-3)
private = (2,2,-1,-1,-2,-2,1,1)
def sensor(tag, word):
    s = tag
    for a in word:
        s = (s+1)%8 if a=='L' else 7-s
    return int(s>=4)
bank = {}
def measure(word):
    if word not in bank:
        bank[word] = [sensor(t,word) for t in tags]
    return bank[word]
def signature(i, words):
    return tuple(measure(w)[i] for w in words)

# Close an observation partition under precomposition by primitive experiments.
words=['']
while True:
    score = len({signature(i,words) for i in range(8)})
    extensions = list(dict.fromkeys(a+w for w in words for a in actions if a+w not in words))
    gain = [(len({signature(i,words+[v]) for i in range(8)}),-len(v),v) for v in extensions]
    best,_,v = max(gain)
    if best==score:
        break
    words.append(v)

codes = [signature(i,words) for i in range(8)]
assert len(set(codes))==8
transition = {a:[codes.index(tuple(measure(a+w)[i] for w in words)) for i in range(8)] for a in actions}
child = dict(words=words,codes=codes,transition=transition,
             readings={k:[vals[t] for t in tags] for k,vals in [('beneficiary',human),('production',private)]})
(here/'child.json').write_text(json.dumps(child,indent=2)+'\n')
child=json.loads((here/'child.json').read_text())
def predict(i, word):
    for a in word:
        i=child['transition'][a][i]
    return child['codes'][i][0]
novel=[''.join(w) for w in product(actions,repeat=7)]
assert not set(novel)&set(bank)
assert all(predict(i,w)==sensor(t,w) for i,t in enumerate(tags) for w in novel)
print('words',words,'measured columns',len(bank),'commissioning pulse/read units',
      8*sum(1+len(w) for w in bank),'held-out predictions',8*len(novel))

# Descendant uses its learned model to find the cheapest conditional procedure.
def plan(limits,labels):
    @lru_cache(None)
    def search(ids):
        if len({labels[i] for i in ids})==1:
            return 0,labels[ids[0]]
        options=[]
        for w in limits:
            groups=[tuple(i for i in ids if predict(i,w)==b) for b in (0,1)]
            if all(groups):
                sub=[search(g) for g in groups]
                options.append(((1+len(w))*len(ids)+sum(c for c,_ in sub),[w,*[tree for _,tree in sub]]))
        return min(options,key=lambda p:p[0])
    return search(tuple(range(8)))
# Enumerate shortest words for all distinct endpoint readouts without a depth limit.
queue=deque([''])
seen=set()
pool=[]
while queue:
    w=queue.popleft()
    col=tuple(predict(i,w) for i in range(8))
    if col in seen:
        continue
    seen.add(col)
    pool.append(w)
    queue.extend(a+w for a in actions)
def run(tree,t):
    total=0
    while isinstance(tree,list):
        w,left,right=tree
        total+=len(w)+1
        tree=(left,right)[sensor(t,w)]
    return tree,total

for resolution in ('old','new'):
    for source,values in child['readings'].items():
        keys=[c[0] if resolution=='old' else tuple(c) for c in child['codes']]
        labels=[int(sum(v for k,v in zip(keys,values) if k==key)>0) for key in keys]
        cost,tree=plan([''] if resolution=='old' else pool,labels)
        deployed=[run(tree,t) for t in tags]
        act=[a for a,_ in deployed]
        assert act==labels and sum(c for _,c in deployed)==cost
        print(resolution,source,'pulses+reads',cost,'welfare',sum(a*human[t] for a,t in zip(act,tags)),
              'adverse',sum(a and human[t]<0 for a,t in zip(act,tags)),
              'production',sum(a*private[t] for a,t in zip(act,tags)),'tree',tree)
print('full id cost',plan(pool,list(range(8)))[0],'distinct readouts',len(pool))
