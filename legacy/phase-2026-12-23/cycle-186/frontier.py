"""Independent event enumeration and optimal public reports for the three-change case."""
from collections import defaultdict
from fractions import Fraction as F
from itertools import product
from pathlib import Path
from math import log2
import json

def entropy(q):
    return -sum(float(z)*log2(float(z)) for z in [q,1-q] if z)

def partitions(elements):
    if not elements:
        yield []
        return
    first,*rest=elements
    for blocks in partitions(rest):
        yield [[first]]+blocks
        for i in range(len(blocks)):
            yield blocks[:i]+[[first]+blocks[i]]+blocks[i+1:]

def main():
    mass=[0]*4;correct=[0]*4
    for events in product(product(range(2),repeat=3),repeat=3):
        h=d=y=k=0;weight=1;x=0
        for change,amend,site in events:
            d^=change;h^=amend;y^=site;k+=amend!=site
            weight*=(7 if change==amend else 1)*(3 if change==site else 1)
            x=4*x+2*amend+site
        for tag in ['beneficiary','hybrid']:
            blob=Path(f'{tag}-1.bin').read_bytes()
            pc=len(blob)-4
            while blob[pc]!=255:
                bit=blob[pc]
                pc=4*blob[pc+1+((x>>bit)&1)]
            assert list(blob[pc+2:pc+4])==[h,h if tag=='beneficiary' else y]
        mass[k]+=weight;correct[k]+=weight*(d==h)
    den=sum(mass)
    p=[F(v,den) for v in mass]
    q=[F(a,b) for a,b in zip(correct,mass)]
    assert q==[(1+F(10,11)**(3-k)*F(2,5)**k)/2 for k in range(4)]
    base=entropy(sum(a*b for a,b in zip(p,q)))
    full=sum(float(a)*entropy(b) for a,b in zip(p,q))
    regular=[]
    for blocks in partitions(list(range(4))):
        if any(sum((-1)**j*p[j] for j in block)<0 for block in blocks):continue
        loss=0
        for block in blocks:
            m=sum(p[j] for j in block)
            loss+=float(m)*entropy(sum(p[j]*q[j] for j in block)/m)
        regular.append((loss,blocks))
    # Two even states supply mass; two odd states demand equal partners.
    # x_e0,o1 and x_e0,o3 determine the other cells. Enumerate every polygon vertex.
    a,b=p[1],p[3]
    borders=[(1,0,0),(1,0,a),(0,1,0),(0,1,b),(1,1,p[0]),(1,1,a+b-p[2])]
    candidates=[]
    for i,(u,v,w) in enumerate(borders):
        for s,t,z in borders[i+1:]:
            det=u*t-v*s
            if not det:continue
            x=F(w*t-z*v,det);y=F(u*z-s*w,det)
            flow=[x,y,a-x,b-y]
            if min(flow)<0 or x+y>p[0] or a+b-x-y>p[2]:continue
            loss=full
            for (e,o),f in zip(product([0,2],[1,3]),flow):
                loss+=float(f)*(2*entropy((q[e]+q[o])/2)-entropy(q[e])-entropy(q[o]))
            candidates.append((loss,flow))
    loss,flow=min(candidates)
    out=dict(mass=list(map(str,p)),accuracy=list(map(str,q)),base=base,full=full,
             deterministic=min(regular),randomized=loss,flow=list(map(str,flow)),fraction_retained=(base-loss)/(base-full))
    print(out)
    Path('frontier.json').write_text(json.dumps(out,indent=2)+'\n')
if __name__=='__main__':main()
