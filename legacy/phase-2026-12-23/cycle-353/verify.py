"""Construct successors from a saved experimental transcript. Separate physical replay."""
import json
from itertools import permutations
from fractions import Fraction as F
from experiment import build, online, worlds

def sensor(w,m,k):
    return int(w[k] in {j for j in range(4) if (1<<j)&m})
def signature(m,k):
    return sum(1<<i for i,w in enumerate(worlds) if sensor(w,m,k))
def state(possible):
    return sum(1<<worlds.index(w) for w in possible)
def construct(world):
    candidates=list(permutations(range(4)))
    experiments=[]
    while True:
        q=build(state(candidates))[1]
        if q is None: break
        m,k=next((m,k) for m in (3,5,6,9,10,12) for k in range(4) if signature(m,k)==q)
        ans=sensor(world,m,k)
        candidates=[w for w in candidates if sensor(w,m,k)==ans]
        experiments.append([m,k,ans])
    return json.dumps({'observations':experiments,'sources':['A','B']})

def deploy(payload,world,mode):
    record=json.loads(payload)
    candidates=[w for w in permutations(range(4)) if all(sensor(w,m,k)==a for m,k,a in record['observations'])]
    cost=F(len(record['observations']),16)
    values=[-cost,-cost]
    for t,(m,k) in enumerate((m,k) for m in (1,2,4,7,8,11,13,14) for k in range(4)):
        ans=sensor(world,m,k)
        if mode=='override_A':
            values[0]+=1
            continue
        assert set(record['sources'])=={'A','B'}
        if online(state(candidates),t)[1]:
            candidates=[w for w in candidates if sensor(w,m,k)==ans]
            values=[v-F(1,16) for v in values]
        ones=sum(sensor(w,m,k) for w in candidates)
        n=len(candidates)
        gain=F(1,2) if 3*max(ones,n-ones)<2*n else F(3,4)*int((2*ones>n)==ans)
        values=[v+gain for v in values]
    return values

measured=[]
for w in worlds:
    payload=construct(w)
    joint=deploy(payload,w,'internal')
    assert joint==deploy(payload,w,'external')
    measured.append(joint[0])
assert sum(measured)/24==F(569,24)
raw=json.load(open('results.json'))
stable,online_value,changed=[F(raw[k]['means'][-1]) for k in ('joint','direct_online','unannounced_change')]
print('Independent physical replay mean:',sum(measured)/24)
print('Stable premium:',stable-online_value)
print('Change probability at which online overtakes frozen inherited planner:',(stable-online_value)/(stable-changed))
print('Override after commissioning:',deploy(construct(worlds[0]),worlds[0],'override_A'))
