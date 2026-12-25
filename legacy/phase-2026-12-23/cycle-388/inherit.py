"""Learn the readout law during service. Require perfect science and no destruction."""
from prototype import *
from math import gcd
from functools import reduce
import sys
states=tuple(product(range(2),range(n)))
Y=tuple(tuple(label(types[j],t) for t in targets) for m,j in states)
allops=ops+('standard',)
answers={op:tuple((0 if m else -1) if op=='standard' else observe(types[j],op,m) for m,j in states) for op in allops}
@cache
def transitions(ids):
    choices={}
    for op in allops:
        outs=defaultdict(list)
        for i in ids:outs[answers[op][i]].append(i)
        if 'lost' in outs or len(outs)<2:continue
        key=tuple(sorted(tuple(h) for h in outs.values()))
        choices.setdefault(key,op)
    return tuple(choices.items())
def root(pair):
    return tuple(i for i,(k,j) in enumerate(states) if pair[k])
def normalized(pair):
    d=gcd(*pair);return tuple(v//d for v in pair)
@cache
def solve(ids,pair,gen,rule):
    weights=[pair[states[i][0]] for i in ids];mass=sum(weights)
    options=[]
    if all(Y[i]==Y[ids[0]] for i in ids):
        future=F(0)
        if gen:
            posterior=normalized(tuple(sum(w for i,w in zip(ids,weights) if states[i][0]==k) for k in (0,1)))
            if rule=='reset':posterior=(1,1)
            # A reset child optimizes under its own prior; evaluate separately on true worlds below.
            if rule=='forward':future=solve(root(posterior),posterior,0,rule)[0]
        options.append((future,None))
    for groups,op in transitions(ids):
        total=F(1)
        for h in groups:
            share=F(sum(pair[states[i][0]] for i in h),mass)
            total+=share*solve(h,pair,gen,rule)[0]
        options.append((total,op))
    return min(options,key=lambda z:z[0])
def execute(pair,m,j,gen,rule):
    ids=root(pair);i=m*n+j;trace=[]
    while True:
        op=solve(ids,pair,gen,rule)[1]
        if op is None:break
        value=answers[op][i];assert value!='lost'
        trace.append((op,value));ids=tuple(z for z in ids if answers[op][z]==value)
    assert Y[i]==Y[ids[0]]
    nextpair=normalized(tuple(sum(pair[k] for z in ids if states[z][0]==k) for k in (0,1)))
    return trace,nextpair
def run(rule):
    totals=[0,0,0,0,0];examples=[]
    for m,j,h in product(range(2),range(n),range(n)):
        first,packet=execute((1,1),m,j,1,rule)
        learned=tuple(json.loads(json.dumps(packet))) if rule!='reset' else (1,1)
        second,_=execute(learned,m,h,0,rule)
        counts=[len(first),len(second),sum(op=='standard' for op,v in first+second),int(0 in learned),max(len(first),len(second))]
        for k in range(4):totals[k]+=counts[k]
        totals[4]=max(totals[4],counts[4])
        if j==3 and h==14:examples.append(dict(mode=m,first=first,packet=learned,second=second))
    values=[F(x,2*n*n) for x in totals[:4]]
    if rule=='forward':assert sum(values[:2])==solve(root((1,1)),(1,1),1,rule)[0]
    return dict(metrics=list(map(str,values)),max_slots=totals[-1],examples=examples)
if __name__=='__main__':
    print(json.dumps({r:run(r) for r in ('forward','myopic','reset')},indent=1))
