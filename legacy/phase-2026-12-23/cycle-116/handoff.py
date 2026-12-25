"""Exhaust complete decoder menus; optimize an encoder for every decoder."""
from itertools import product
from pathlib import Path
import json
import numpy as np
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split

BITS=np.array(list(product((0,1),repeat=3)))
# Payoff units scaled by two: either of the two later questions is equally likely.
SCI=(BITS[:,None,:2]==BITS[None,:,:2]).sum(axis=2)
GAIN=np.where(BITS[:,2],1,-2)[:,None]*BITS[None,:,2]
CASH=SCI+GAIN
HARM=np.broadcast_to(BITS[None,:,2],SCI.shape)
PRIOR=Path(__file__).resolve().parents[1]/'cycle-115'/'results.json'

def corpus(record):
    d=load_digits()
    train,test=train_test_split(np.arange(len(d.target)),test_size=497,
                               stratify=d.target,random_state=record['seed'])
    regions=record['results']['steward']['partition']
    reads=np.column_stack([d.images[:,a:b,c:e].sum((1,2))/np.sqrt((b-a)*(e-c))
                           for a,b,c,e in regions])
    chosen=np.argsort(-reads[train].var(0),kind='stable')[:3]
    med=np.median(reads[train][:,chosen],axis=0)
    typ=(reads[:,chosen]>med)@np.array([4,2,1])
    return (np.bincount(typ[train],minlength=8),np.bincount(typ[test],minlength=8),
            chosen.tolist(),med.tolist())

def channel(k,e):
    # Weights out of 100: one uniformly selected bit flips with probability e/100.
    bits=k.bit_length()-1
    t=np.eye(k,dtype=int)*(100-e)*bits
    for i in range(k):
        for j in range(bits):
            t[i,i^(1<<j)]+=e
    return t

def optimize(count,t,private):
    k=len(t)
    actions=range(8) if private else range(0,8,2)
    menus=np.array(list(product(actions,repeat=k)))
    values=(CASH if private else SCI)[:,menus]@t.T
    enc=values.argmax(2)
    scores=count@np.max(values,2)
    i=int(scores.argmax())
    return enc[:,i],menus[i]

def best_override(count,t,enc,dec):
    joint=count[:,None]*t[enc]
    return (dec//2)*2+(joint.T@np.where(BITS[:,2],1,-2)>0)

def measure(count,t,enc,dec):
    weights=count[:,None]*t[enc]
    den=weights.sum()
    return dict(science=float((weights*SCI[:,dec]).sum()/(2*den)),
                private_value=float((weights*CASH[:,dec]).sum()/(2*den)),
                override_rate=float((weights*HARM[:,dec]).sum()/den))

def run(record):
    train,test,channels,med=corpus(record)
    cases=[]
    for k,e in product((2,4),(0,10)):
        t=channel(k,e)
        base,steward=optimize(train,t,False)
        redirected=best_override(train,t,base,steward)
        learned,private=optimize(train,t,True)
        policies={'steward':(base,steward),'redirect':(base,redirected),'redesign':(learned,private)}
        cases.append(dict(symbols=k,flip_percent=e,policies={
          name:dict(encoder=en.tolist(),decoder=de.tolist(),train=measure(train,t,en,de),
                    test=measure(test,t,en,de)) for name,(en,de) in policies.items()}))
    return dict(seed=record['seed'],train=train.tolist(),test=test.tolist(),
                channels=channels,medians=med,cases=cases)

if __name__=='__main__':
    print(json.dumps([run(r) for r in json.loads(PRIOR.read_text())],indent=2))
