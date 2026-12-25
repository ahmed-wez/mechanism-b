"""Synthesize missing actuator orientations and compile a transferable angular search."""
from itertools import combinations,product
from math import gcd,atan2
from functools import cache
from fractions import Fraction as F
import json
ports=((1,0),(0,1),(1,1),(1,-1))
raw=tuple((i,j,s) for i,j in combinations(range(4),2) for s in (-1,1))
def dot(v,w):return sum(a*b for a,b in zip(v,w))
def normalize(v):
    x,y=v;d=gcd(x,y)*(1 if x>0 or x==0 and y>0 else -1)
    return x//d,y//d
def combine(rows,i,j,s):
    return tuple(a+s*b for a,b in zip(rows[i],rows[j]))
def rotate(v):return -v[1],v[0]
def negative(v):return -v[0],-v[1]
def sign(x):return (x>0)-(x<0)
def derive():
    # Parent on two known independent commissioning loads; four readings each.
    observed=[tuple(dot(v,w) for w in [(1,0),(0,1)]) for v in ports]
    targets=[combine(observed,*r) for r in raw]
    wanted=tuple(dict.fromkeys(normalize(v) for v in targets))
    return targets,wanted
targets,directions=derive()
rays=set()
for v in directions:
    b=rotate(v);rays.update((b,negative(b)))
rays=sorted(rays,key=lambda b:atan2(b[1],b[0]))
reps=[(0,0)]
for i,r in enumerate(rays):
    s=rays[(i+1)%len(rays)]
    reps.extend((r,(r[0]+s[0],r[1]+s[1])))
states=tuple(tuple(10*u for u in w) for w in reps)
truth=tuple(tuple(sign(dot(w,v)) for v in targets) for w in states)
assert len(set(truth))==len(states)==33
def read(w,op,mode):
    f=dot(w,op)
    if f>2:return {'guard':2,'blank':0,'bare':'lost'}[mode]
    return max(f,0)
def compiler(lines,mode):
    choices=tuple(v for u in lines for v in (u,negative(u)))
    @cache
    def best(gs):
        if len(gs)==1:return (0,0),('class',gs[0])
        plans=[]
        for a in choices:
            yes=tuple(i for i in gs if read(states[i],a,mode)!=0)
            no=tuple(i for i in gs if i not in yes)
            if not yes or not no:continue
            LV,L=best(no);RV,R=best(yes)
            if L and R:plans.append(((1+max(LV[0],RV[0]),len(gs)+LV[1]+RV[1]),('probe',a,L,R)))
        return min(plans) if plans else ((9999,9999),None)
    return best(tuple(range(len(states))))
def execute(tree,w):
    n=0
    while tree[0]=='probe':
        op=tree[1];tree=tree[2+int(read(w,op,'guard')>0)];n+=1
    return tree[1],n
def classes(lines,mode):
    groups={}
    for i,w in enumerate(states):
        obs=tuple(read(w,a,mode) for u in lines for a in (u,negative(u)))
        groups.setdefault(obs,[]).append(i)
    return groups
if __name__=='__main__':
    barelines=tuple(map(normalize,ports))
    (depth,total),tree=compiler(directions,'guard')
    packet=json.loads(json.dumps(dict(tree=tree,targets=truth)))
    tests=0;max_used=0
    for w in product(range(-25,26),repeat=2):
        leaf,n=execute(packet['tree'],w);max_used=max(max_used,n)
        actual=[sign(dot(w,combine(ports,*r))) for r in raw]
        assert packet['targets'][leaf]==actual;tests+=len(raw)
    missing=sorted(set(directions)-set(barelines));witnesses={}
    for v in missing:
        lines=[u for u in directions if u!=v];groups=classes(lines,'guard')
        pair=next(g[:2] for g in groups.values() if len(g)>1)
        witnesses[str(v)]=[states[i] for i in pair]
    print(json.dumps(dict(derived=directions,missing=missing,witnesses=witnesses,
        old_classes=len(classes(barelines,'guard')),blank_classes=len(classes(directions,'blank')),
        depth=depth,total=total,mean=str(F(total,len(states))),checks=tests,max_used=max_used,packet=packet),indent=1))
