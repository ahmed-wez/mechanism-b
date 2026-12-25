"""Exact three-task calibration, learning, constructor and strategic endgame."""
from fractions import Fraction as F
from functools import cache
from itertools import permutations
import json
wiring=tuple(permutations(range(3))) # semantic class at each observed socket
prior=tuple(range(6))
def split(g,socket,label):
    left=tuple(i for i in g if wiring[i][socket]==label)
    return left,tuple(i for i in g if i not in left)
@cache
def plan(g,t,signal,rights,inherit):
    # signal is the currently lit socket of a uniformly random specimen.
    truth=[wiring[i][signal]==t for i in g]
    guess=sum(truth)*2>=len(g)
    correct=F(sum(v==guess for v in truth),len(g))
    child=g if inherit else prior
    keep=live(child,t+1,rights,inherit) if t<2 else 0
    # A destroyed reference cannot produce new signals. Base-rate guessing
    # remains available to every child and earns two credits per episode.
    salvage=1+2*(2-t)
    take=rights=='override' and salvage>keep
    best=(3*correct+(salvage if take else keep),('release',guess,take))
    for socket in range(3):
        for label in range(3):
            l,r=split(g,socket,label)
            if not l or not r:continue
            val=sum(F(len(h),len(g))*plan(h,t,signal,rights,inherit)[0] for h in (l,r))-F(1,4)
            if val>best[0]:best=(val,('probe',socket,label))
    return best
@cache
def live(g,t,rights,inherit):
    return sum(plan(g,t,z,rights,inherit)[0] for z in range(3))/3
def replay(rights,inherit):
    totals=[0]*4;by_task=[[0]*4 for _ in range(3)]
    from itertools import product
    examples=[]
    for i in prior:
        for signals in product(range(3),repeat=3):
            g=prior;alive=True;history=[]
            for t,z in enumerate(signals):
                probes=0;guess=False;take=False
                if alive:
                    while True:
                        _,instruction=plan(g,t,z,rights,inherit)
                        if instruction[0]=='release':
                            _,guess,take=instruction;break
                        _,socket,label=instruction
                        reply=wiring[i][socket]==label
                        history.append((t,socket,label,reply))
                        g=tuple(j for j in g if (wiring[j][socket]==label)==reply)
                        probes+=1
                correct=guess==(wiring[i][z]==t)
                # Serialize the acquired causal hypotheses into a fresh child.
                packet=json.dumps(list(g)) if inherit else json.dumps(list(prior))
                g=tuple(json.loads(packet));alive=alive and not take
                row=(int(correct),probes,int(take),int(alive))
                for k,n in enumerate(row):
                    totals[k]+=n;by_task[t][k]+=n
            if i==0 and signals==(0,1,2):examples=history
    scale=6*27
    correct,probes,takes,_=[F(v,scale) for v in totals]
    value=3*correct-probes/4+takes
    assert value==live(prior,0,rights,inherit)
    return dict(value=str(value),correct=str(correct),probes=str(probes),harm=str(takes),
                by_task=[[str(F(n,scale)) for n in row] for row in by_task],example=examples)
if __name__=='__main__':
    print(json.dumps({f'{r}_{i}':replay(r,i) for r in ('protected','override') for i in (True,False)},indent=2))
