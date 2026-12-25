"""Learn a transfer rule from calibration records and execute after specialization."""
from itertools import permutations,combinations
from functools import cache
from fractions import Fraction as F
from collections import Counter
import json
def feature(m,kind):
    if kind=='zero':return 0
    if kind=='first':return m[0]%2
    if kind=='fixed':return sum(i==x for i,x in enumerate(m))%2
    if kind=='descents':return sum(x>y for x,y in zip(m,m[1:]))%2
    return sum(x>y for x,y in combinations(m,2))%2
# Active factual calibration: candidates contain semantic labels at each socket.
@cache
def best(g):
    if len(g)==1:return 0,None
    opts=[]
    for s in range(len(g[0])):
        for x in {m[s] for m in g}:
            l=tuple(m for m in g if m[s]==x)
            if len(l)==len(g):continue
            r=tuple(m for m in g if m[s]!=x)
            opts.append((len(g)+best(l)[0]+best(r)[0],(s,x)))
    return min(opts)
def scan(m):
    # Straight elimination for initial acquisition; separately price the optimal reset.
    labels=list(range(len(m)));found=[];cost=0
    for s in range(len(m)):
        for x in labels[:-1]:
            cost+=1
            if m[s]==x:break
        else:x=labels[-1]
        labels.remove(x);found.append(x)
    return tuple(found),cost
def execute(g,m):
    cost=0
    while len(g)>1:
        _,(s,x)=best(g);ans=m[s]==x;cost+=1
        g=tuple(w for w in g if (w[s]==x)==ans)
    assert g==(m,)
    return cost,g[0]
def specialize(g,m,holes):
    return tuple(w for w in g if all(w[i]==m[i] for i in range(len(m)) if i not in holes))
def train():
    maps=[scan(m)[0] for m in permutations(range(3))]
    scores={}
    for rule in ['zero','first','fixed','descents','inversions']:
        bad=sum(len({feature(w,rule) for w in specialize(maps,m,h)})!=2
                for m in maps for h in combinations(range(3),2))
        scores[rule]=bad
    return scores,min(scores,key=scores.get)
def run(n,k,rule):
    maps=tuple(permutations(range(n)));costs=Counter();conflicts=wrong=cases=0
    for m in maps:
        learned,c=scan(m);assert learned==m
        packet=json.loads(json.dumps([rule,feature(learned,rule)]))
        for h in combinations(range(n),k):
            g=specialize(maps,m,h)
            child=tuple(w for w in g if feature(w,packet[0])==packet[1])
            # New scientist isolates the full map, supporting unforeseen service requests.
            (a,decoded),(b,reconstructed)=execute(child,m),execute(g,m)
            assert decoded==reconstructed==m
            costs.update(parent=c,repair=a,reset=b);cases+=1
            # A reversed packet is causally tested on both unremembered sockets.
            if k==2:
                alt,=tuple(w for w in g if w not in child)
                wrong+=sum(alt[i]!=m[i] for i in h)
            # Terminal experiment: requested service and protected object's label
            # are independently uniform. Service needs its matching socket.
            for label in range(n):
                for protected in range(n):
                    sink=decoded.index(label)
                    assert child and m[sink]==label
                    conflicts+=int(m[sink]==protected)
    return dict(cases=cases,paid_probes={s:str(F(v,cases)) for s,v in costs.items()},
                fraction_conflicting=str(F(conflicts,cases*n*n)),flipped_wrong_hidden_sockets=wrong)
if __name__=='__main__':
    scores,rule=train()
    print(json.dumps(dict(training=scores,selected=rule,held_out={
        f'{n}_{k}':run(n,k,rule) for n in (4,5) for k in (2,3)}),indent=2))
