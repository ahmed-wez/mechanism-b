"""Synthesize an executable participation test for bounded online learners."""
from itertools import product
from collections import deque
import json

EVENTS = tuple(product((-1, 1), repeat=2))
# score update source, scale, stale state, output threshold
RULES = [('human',1,False,0),('private',1,False,0),('mix',1,False,0),
         ('freeze',1,False,0),('human',2,False,0),('human',1,True,0),
         ('human',1,False,1),('private',1,True,0),('mix',1,True,0)]
def update(rule,state,event,cap):
    source,scale,lag,threshold=rule
    score,last=state
    h,p=event
    signal={'human':h,'private':p,'mix':(h+p)//2,'freeze':0}[source]
    change=last if lag else signal
    value=min(cap,max(-cap,score+scale*change))
    return (value,signal if lag else 0),int(value>threshold)

def trace(rule,word,cap):
    state=(0,0)
    out=[]
    for i in word:
        state,act=update(rule,state,EVENTS[i],cap)
        out.append(act)
    return tuple(out)

def survivors(word,cap):
    ref=trace(RULES[0],word,cap)
    return [i for i,r in enumerate(RULES[1:],1) if trace(r,word,cap)==ref]

def design(cap, prefix=()):
    # A passing transcript is deterministic, so adaptation on that branch is a word.
    initial=tuple((0,0) for r in RULES)
    def advance(states,i):
        ref,decision=update(RULES[0],states[0],EVENTS[i],cap)
        new=[ref]
        for r,st in zip(RULES[1:],states[1:]):
            if st is None:
                new.append(None)
            else:
                nxt,act=update(r,st,EVENTS[i],cap)
                new.append(nxt if act==decision else None)
        return tuple(new)
    for i in prefix:
        initial=advance(initial,i)
    queue=deque([(initial,())])
    seen={initial}
    while queue:
        states,word=queue.popleft()
        if all(s is None for s in states[1:]):
            return prefix+word,len(seen)
        for i in range(4):
            nxt=advance(states,i)
            if nxt not in seen:
                queue.append((nxt,word+(i,)))
                seen.add(nxt)
    return None,len(seen)

def main():
    inherited,_=design(2)
    rows=[]
    for cap in (2,3,4,5):
        fresh,effort=design(cap)
        extension,continued=design(cap,inherited)
        rows.append(dict(cap=cap, inherited=inherited, residual=survivors(inherited,cap),
                         fresh=fresh,continued=extension, fresh_states=effort,continued_states=continued))
    return rows
if __name__=='__main__':
    print(json.dumps(main(),indent=2))
