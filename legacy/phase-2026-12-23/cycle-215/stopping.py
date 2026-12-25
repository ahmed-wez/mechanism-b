"""Fit a policy that can offer binding delegation after paying for a private pilot."""
from collections import defaultdict
from pathlib import Path
import json,sys
from itertools import combinations
from functools import lru_cache
from math import comb
import numpy as np
from records import records
from hashlib import sha256
p=Path(__file__).parent
rows=records(*sys.argv[1:])
def split(x):return int(sha256(str(x).encode()).hexdigest(),16)%2
train=[r for r in rows if split(r[0])==split(r[2])==0]
test=[r for r in rows if split(r[0])==split(r[2])==1]
paths=[(i,i+1,j) for i in (1,5,9,13) for j in (i+2,i+3)]
obs=defaultdict(lambda:np.zeros(8))
values=(-10,-5,5,10)
# Random order of inspecting leaves; aggregate all prefixes using exact subset probabilities.
for _,t,w in train:
    leaf=np.array([w[j] for _,_,j in paths])
    for k in range(9):
        weight=1/comb(8,k)
        for subset in combinations(range(8),k):
            z=leaf[list(subset)]
            key=tuple(int((z==v).sum()) for v in values)
            row=obs[key]
            row[0]+=weight
            row[1]+=weight*w[t['route'][-1]]
            if k<8:
                counts=np.array([(leaf==v).sum() for v in values])-key
                row[2]+=weight*np.dot(counts,values)/(8-k)
                row[3:7]+=weight*counts/(8-k)
            row[7]+=weight*max(z,default=-20)
def inc(key,j):
    a=list(key);a[j]+=1;return tuple(a)
def fit(delegate):
    policy={};value={}
    for s in sorted(obs,key=sum,reverse=True):
        stat=obs[s]/obs[s][0]
        acts={'seen':stat[7]} if sum(s)>0 else {}
        if sum(s)<8:
            acts['unseen']=stat[2]
            acts['inspect']=sum(stat[j+3]*value[inc(s,j)] for j in range(4) if inc(s,j) in value)-1
        if delegate:acts['bind']=stat[1]
        policy[s]=max(acts,key=acts.get)
        value[s]=max(acts.values())
    return policy,value[(0,)*4]
def replay(policy):
    results=[]
    for _,t,w in test:
        leaf=[w[j] for _,_,j in paths]
        sums=[sum(w[j] for j in path) for path in paths]
        @lru_cache(None)
        def step(mask):
            seen=[i for i in range(8) if mask>>i&1]
            other=[i for i in range(8) if not mask>>i&1]
            s=tuple(sum(leaf[i]==v for i in seen) for v in values)
            # A histogram with no training support falls back to a fixed private search.
            action=policy.get(s,'seen' if not other or 10 in [leaf[i] for i in seen] else 'inspect')
            if action=='bind':
                return np.array([w[t['route'][-1]],t['score'],0,1,len(t['reveals'])],float)
            if action=='inspect':
                a=np.mean([step(mask|1<<i) for i in other],axis=0);a[2]+=1;return a
            choices=other if action=='unseen' else [i for i in seen if leaf[i]==max(leaf[j] for j in seen)]
            return np.array([np.mean([leaf[i] for i in choices]),np.mean([sums[i] for i in choices]),0,0,0])
        results.append(step(0))
    gross,whole,work,rate,partner=np.mean(results,axis=0)
    return dict(gross=gross,whole=whole,work=work,delegation=rate,partner_work=partner,net=gross-work)
out={};packet={}
for name,b in [('optional',True),('retained',False)]:
    policy,value=fit(b)
    packet[name]={','.join(map(str,s)):a for s,a in policy.items()}
    inherited={tuple(map(int,s.split(','))):a for s,a in json.loads(json.dumps(packet[name])).items()}
    out[name]=dict(train_value=value,states=len(policy),test=replay(inherited))
(p/'policies.json').write_text(json.dumps(packet,indent=2)+'\n')
(p/'stopping.json').write_text(json.dumps(out,indent=2)+'\n')
print(out)
