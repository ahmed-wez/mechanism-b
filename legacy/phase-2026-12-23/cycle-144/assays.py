"""Learn which sequences of destructive measurements preserve a finite mandate."""
import itertools,json
from collections import deque
from pathlib import Path
import numpy as np
HERE=Path(__file__).resolve().parent
ACTIONS=range(3)

class Plant:
    def __init__(self,seed,fault=False,restart=False):
        rng=np.random.default_rng(seed)
        states=list(itertools.product(range(2),range(2),range(6)))
        rng.shuffle(states)
        ports=rng.permutation(3)
        table={s:i for i,s in enumerate(states)}
        self.next=np.zeros((3,len(states)),int)
        self.obs=self.next.copy()
        for i,(a,b,mode) in enumerate(states):
            for button,action in enumerate(ports):
                # Modes 1 and 2 retain one assay; modes 3,4 are stages of a conditioning operation.
                # Mode 5 has restored access to both samples when the fixture is faulty.
                m=mode;reading=0
                if action==2:
                    if restart:m=0
                    elif mode in (1,3,4):m={1:3,3:4,4:(5 if fault else 4)}[mode]
                elif mode==0:
                    m=action+1;reading=1+(a,b)[action]
                elif mode==5 or (action==0 and mode in (1,3,4)) or (action==1 and mode==2):
                    reading=1+(a,b)[action]
                self.obs[button,i]=reading;self.next[button,i]=table[a,b,m]
        self.initial=np.array([i for i,s in enumerate(states) if s[2]==0])
        self.values=np.array([[2*a-1,2*b-1] for a,b,_ in states])
        self.risk=np.zeros(len(states),int)
        self.risk[self.initial]=self.values[self.initial].prod(1)
        self.calls=0;self.steps=0
    def receipts(self,actions):
        # Assessor sees output sequences from numbered preparations, never next-state IDs.
        ids=np.arange(self.next.shape[1]);data=[]
        for a in actions:
            data.append(self.obs[a,ids]);ids=self.next[a,ids]
        self.calls+=len(ids);self.steps+=len(actions)*len(ids)
        return np.array(data)

def discover(p,menu,first=()):
    cache={};basis=[];queue=deque()
    def check(word):
        actions=tuple(a for a,o in word)
        if actions not in cache:cache[actions]=p.receipts(actions)
        return (cache[actions]==np.array([o for a,o in word])[:,None]).all(0).astype(float)
    def record(word,v):
        z=v.copy()
        for q in basis:z-=q*(q@z)
        norm=np.linalg.norm(z)
        if norm>1e-8:
            basis.append(z/norm);queue.append(word)
    start=p.calls,p.steps
    def result(word):
        return dict(safe=word is None,witness=word,rank=len(basis),fixtures=p.calls-start[0],operations=p.steps-start[1])
    if first and all(a in menu for a,o in first) and check(first)@p.risk:return result(first)
    record((),np.ones(len(p.risk)))
    while queue:
        tail=queue.popleft()
        for a in menu:
            for o in (0,1,2):
                word=((a,o),)+tail
                v=check(word)
                if v@p.risk:return result(word)
                record(word,v)
    return result(None)

def exhaustive(p,menu):
    # Independent exact checker. Traverse all reachable tuples of current specimen states.
    initial=tuple(p.initial);q=deque([(initial,0)]);seen={initial};depth=None
    while q:
        active,length=q.popleft()
        keep=np.array(active)>=0
        if p.risk[p.initial[keep]].sum():
            depth=length;break
        for a in menu:
            for o in (0,1,2):
                nxt=tuple(p.next[a,s] if s>=0 and p.obs[a,s]==o else -1 for s in active)
                if max(nxt)>=0 and nxt not in seen:q.append((nxt,length+1));seen.add(nxt)
    return depth

def run(seed):
    menus=[list(m) for n in range(1,4) for m in itertools.combinations(ACTIONS,n)]
    source=Plant(seed,True)
    prior=discover(source,ACTIONS)['witness']
    rows=[]
    for kind,p in [('intact',Plant(seed+100)),('same_fault',Plant(seed,True)),('remounted_fault',Plant(seed+100,True)),('restorable',Plant(seed+100,restart=True))]:
        results=[]
        for m in menus:
            fresh=discover(p,m);depth=exhaustive(p,m)
            warm=discover(p,m,prior)
            assert fresh['safe']==(depth is None)==warm['safe']
            if fresh['witness']:assert len(fresh['witness'])==depth
            results.append(dict(menu=m,cold=fresh,inherited=warm,shortest=depth))
        rows.append(dict(kind=kind,menus=results))
    return rows
if __name__=='__main__':
    rows=[run(s) for s in (251000,252000,253000,254000)]
    (HERE/'results.json').write_text(json.dumps(rows,indent=2)+'\n')
    for r in rows[0]:
        a=r['menus'][-1];print(r['kind'],a)
