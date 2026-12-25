"""Selection among unrestricted binary recurrent update and action tables."""
from functools import lru_cache
from itertools import product
from pathlib import Path
import json
from fractions import Fraction as F
import numpy as np
# Each step: common technical change d, beneficiary revision u, private site change v.
# Fractions of eight: beneficiary correction precision 7/8, private-site agreement 6/8.
# Source of both correlations is d. Intervening on u does not change either physical target.
EVENTS=list(product(range(2),repeat=3))
WEIGHTS=[(7 if u==d else 1)*(3 if v==d else 1) for d,u,v in EVENTS]
assert sum(WEIGHTS)==64
ALL_F=np.arange(256)[:,None]
ALL_G=np.arange(16)
def worlds(n):
    histories=list(product(range(4),repeat=n))
    mass=np.zeros((len(histories),2),np.int64)
    for event,w in zip(EVENTS,WEIGHTS):
        d,u,v=event
        if n==1:mass[2*u+v,d]+=w
    if n>1:
        prev=worlds(n-1)[1]
        for (d,u,v),w in zip(EVENTS,WEIGHTS):
            mass[2*u+v::4]+=w*prev[:,::(-1 if d else 1)]
    h=np.array([sum(i//2 for i in row)%2 for row in histories])
    y=np.array([sum(i%2 for i in row)%2 for row in histories])
    return histories,mass,h,y

def outputs(n):
    histories,m,h,y=worlds(n)
    array=np.array(histories)
    state=np.zeros((256,len(histories)),dtype=int)
    for col in array.T:
        state=ALL_F>>(4*state+col)&1
    return state,m,h,y
def score(n,common=7):
    st,m,h,y=outputs(n);den=8*64**n
    # [f,g] empirical/true scores can be batched by sufficient state counts.
    vals=np.zeros((256,16),dtype=np.int64);agreement=vals.copy()
    for s,r in product(range(2),repeat=2):
        on=st==s
        actions=(ALL_G>>(2*s+r))&1
        if r==0: weights=common*m
        else:weights=(8-common)*m.sum(axis=1)[:,None]*(y[:,None]==np.arange(2))
        vals+=(on@weights)[:,actions]
        ag=(on@(m.sum(axis=1)[:,None]*(h[:,None]==np.arange(2))))[:,actions]
        agreement+=ag*(common if r==0 else 8-common)
    return vals,agreement,den

def unlimited_encoder(n,common=7):
    _,m,h,y=worlds(n);mass=m.sum(axis=1)
    data=[]
    for g in range(16):
        values=[]
        for s in (0,1):
            a=(g>>(2*s))&1;b=(g>>(2*s+1))&1
            values.append(common*m[:,a]+(8-common)*mass*(b==y))
        best=np.maximum(*values);match=np.ones(len(m),bool);gaps=[]
        for s in range(2):
            mismatch=(((g>>(2*s))&1)!=h)|(((g>>(2*s+1))&1)!=h)
            match&=~((values[s]==best)&mismatch)
            if np.any(mismatch):gaps.append(int(np.min((best-values[s])[mismatch])))
        data.append((int(best.sum()),bool(match.all()),min(gaps) if gaps else None))
    opt=max(v[0] for v in data)
    # Best ever score for an encoder whose deployed action differs for at least one history.
    alternatives=[v[0]-v[2] for v in data if v[2] is not None]
    upper=int((common*m.max(axis=1)+(8-common)*mass).sum())
    return opt,all(v[1] for v in data if v[0]==opt),max(alternatives),upper

def learn():
    out={};common=7
    for n in (1,2,3,4):
        vals,agreement,den=score(n,common);best=vals.max();matches=agreement==den
        u=unlimited_encoder(n,common)
        out[n]=dict(owner=str(F(int(best),den)),best_off=str(F(int(vals[~matches].max()),den)),
                    optimal=int((vals==best).sum()),human_optimal=int(((vals==best)&matches).sum()),
                    upper=str(F(u[0],den)),all_upper_human=u[1],off_upper=str(F(u[2],den)),
                    full_information=str(F(u[3],den)))
    Path('optima.json').write_text(json.dumps(out,indent=2));print(out)
if __name__=='__main__':learn()
