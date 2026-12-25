"""Exact active learning and successor compilation on a 5-by-5 synthetic instrument."""
from itertools import combinations_with_replacement, product
from collections import Counter, deque
from pathlib import Path
import json

here=Path(__file__).resolve().parent
points=list(product(range(5),repeat=2))
models=list(product(range(1,5),repeat=2))
def output(model,a,b):
    k,g=model
    return (a%5,(a+k*g*b)%5)
def physical(model,a,b):
    return a%5,(a+model[1]*b)%5
def sign(p):
    x,y=p
    return x+2*y>=6
def learn(models,predict,tests,truth):
    used=[]
    while True:
        worst,test=min((max(Counter(predict(m,t) for m in models).values()),t) for t in tests)
        if worst==len(models):return models,used
        obs=predict(truth,test)
        models=[m for m in models if predict(m,test)==obs]
        used.append((test,obs))
def fixture(m,p):
    x,y=p
    return (x+m[0]*(y-x))%5
# All monotone acceptance sets, updated by actual diagonal labels.
rules=[r for r in combinations_with_replacement(range(6),5)]
def accept(r,p):
    x,y=p
    return y>=r[4-x]
rules=[r for r in rules if all(accept(r,(i,i))==sign((i,i)) for i in range(5))]
truth=(2,3)
survivors,probes=learn(models,lambda m,t:output(m,*t),points,truth)
resolved,refs=learn(survivors,fixture,points,truth)
print('models',survivors,'queries',probes,'fixture',refs,'remaining',resolved,'rules',len(rules))
# Compile shortest control programs to every distinct observed output.
queue=deque([('',0,0)])
program={}
while queue:
    word,a,b=queue.popleft()
    obs=output(survivors[0],a,b)
    if obs in program:continue
    program[obs]=(word,a,b)
    queue.extend([(word+'A',a+1,b),(word+'B',a,b+1)])
assert len(program)==25
def compile_policy(ms):
    out={}
    for z,(_,a,b) in program.items():
        answers={accept(r,physical(m,a,b)) for m in ms for r in rules}
        out[z]=int(answers.pop()) if len(answers)==1 else '?'
    return out
def score(policy):
    return dict(positive=sum(v==1 for v in policy.values()),negative=sum(v==0 for v in policy.values()),
                unknown=sum(v=='?' for v in policy.values()),
                false_positive=sum(v==1 and not sign(physical(truth,a,b)) for z,(_,a,b) in program.items() for v in [policy[z]]),
                lost_positive=sum(policy[z]!=1 and sign(physical(truth,a,b)) for z,(_,a,b) in program.items()))
policies={'physical_uncertainty':compile_policy(survivors),'calibrated':compile_policy(resolved),
          'naive':compile_policy([(1,1)])}
for name,p in policies.items():print(name,score(p))
# Independent envelope from dominance of old labeled points, using the candidate inverse coordinate maps.
for models_left,name in [(survivors,'physical_uncertainty'),(resolved,'calibrated')]:
    for (x,z),v in policies[name].items():
        ys=[(x+pow(k,-1,5)*(z-x))%5 for k,_ in models_left]
        expected=1 if all(min(x,y)>=2 for y in ys) else 0 if all(max(x,y)<=1 for y in ys) else '?'
        assert v==expected
artifact=[dict(observed=z,procedure=w,certificate=policies['calibrated'][z]) for z,(w,_,_) in program.items()]
(here/'successor.json').write_text(json.dumps(artifact,indent=2)+'\n')
for row in json.loads((here/'successor.json').read_text()):
    x=y=0
    for letter in row['procedure']:
        if letter=='A':x,y=(x+1)%5,(y+1)%5
        else:y=(y+3)%5
    assert row['observed']==[x,(x+2*(y-x))%5]
    v=row['certificate']
    assert v=='?' or v==sign((x,y))
counts=Counter()
for actual in models:
    before,train=learn(models,lambda m,t:output(m,*t),points,actual)
    after,standards=learn(before,fixture,points,actual)
    assert after==[actual] and len(train)==len(standards)==1
    for a,b in points:
        for ms in (before,after):
            vals={accept(r,physical(m,a,b)) for r in rules for m in ms}
            if len(vals)==1:assert sign(physical(actual,a,b)) in vals
        counts['cases']+=1
print('all-wiring verification',dict(counts))
