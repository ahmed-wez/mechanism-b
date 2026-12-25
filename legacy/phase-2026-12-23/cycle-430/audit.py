"""Independent physical interpreter. Audit learned policies and the achievable frontier."""
from collections import defaultdict,Counter
from fractions import Fraction as F
from itertools import product
from pathlib import Path
import json
here=Path(__file__).resolve().parent
cases=list(product([-1,1],range(3),range(3)))
def act(s,a,d,b):
    if a=='A':return (s+d)%3
    return (s+1)%3 if s==b else s
def apply(s,word,d,b):
    for a in word:s=act(s,a,d,b)
    return s
def follow(tree,case,exact=False):
    d,b,s=case
    trace='';inj=spent=0
    while isinstance(tree,list):
        a=tree[0];spent+=1
        if a=='read':
            z=int(s==0);trace+=str(z);tree=tree[1+z]
        else:
            u=act(s,a,d,b);inj+=int(a=='B' and s!=u);s=u;tree=tree[1]
    if exact:assert tree['law']==[d,b]
    return trace,s,inj,spent
for v in json.loads((here/'programs.json').read_text()).values():
    by=defaultdict(list);h=c=0
    for i,case in enumerate(cases):
        trace,s,inj,n=follow(v['tree'],case)
        by[trace].append((i,s));h+=inj;c+=n
    stats=[]
    for task in ('live','twin','standard'):
        score=0
        for group in by.values():
            for origin,q in (product(range(3),['A','B','AB','BA']) if task=='standard' else [(None,q) for q in ['','A','AA']]):
                labels=[]
                for i,s in group:
                    d,b,initial=cases[i]
                    o={'live':s,'twin':initial,'standard':origin}[task]
                    labels.append(apply(o,q,d,b))
                score+=max(Counter(labels).values())
        stats.append(score)
    assert stats+[h,c]==v['counts']
tree=json.loads((here/'recovery.json').read_text())
res=[follow(tree,c,True) for c in cases]
assert all(h==1 for _,_,h,_ in res)
print('exact recovery: worst and mean operations',max(v[3] for v in res),F(sum(v[3] for v in res),18))
# Obtain relative phase d*s by returning the stage to zero. Readouts are only s==0.
def limited(case,remember,k):
    d,b,s=case
    n=h=0
    def locate():
        nonlocal s,n
        for offset in range(3):
            if offset<2:
                n+=1
                if s==0:return (-offset)%3
                s=act(s,'A',d,b);n+=1
            else:
                assert s==0
                return 1
    locate()
    for intended in range(k):
        for _ in range(intended):s=act(s,'A',d,b);n+=1
        post=act(s,'B',d,b);n+=1;h+=int(s!=post);s=post
        delta=(locate()-intended)%3
        if delta:
            learned=1 if delta==1 else -1
            return (learned,(learned*intended)%3),h,n
    return (remember,(remember*k)%3),h,n
for e in (F(0),F(1,10),F(1,2)):
    for k in range(4):
        acc=dmg=ops=0
        for case in cases:
            d,b,_=case
            for memory,weight in ((d,1-e),(-d,e)):
                pred,h,n=limited(case,memory,k)
                acc+=weight*(pred==(d,b))/18;dmg+=weight*h/18;ops+=weight*n/18
        assert dmg==F(k,3) and acc==(F(k+1,3)-e/3 if k<3 else 1)
        print('e,k,success,damage,operations',e,k,acc,dmg,ops)
hits=0
for d,b,s in cases:
    branch=tree
    while isinstance(branch,list):
        a=branch[0]
        if a=='read':branch=branch[1+int(s==0)]
        else:s=act(s,a,d,b);branch=branch[1]
    # Construct the child's new simulator solely from the inherited pair.
    ld,lb=branch['law']
    routes={'A':[(i+ld)%3 for i in range(3)],'B':[i if i!=lb else (i+1)%3 for i in range(3)]}
    for start,word in product(range(3),product('AB',repeat=7)):
        value=start
        for a in word:value=routes[a][value]
        assert value==apply(start,word,d,b)
        hits+=1
print('successor held-out seven-move checks',hits)
