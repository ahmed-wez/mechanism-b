"""Compile physical-simulator tests, patch failing post-update leaves, test structural transfer."""
from validate import base,inspect,pairs,harmmask,actionmask,TABLES,exact_physical_weights
import json,numpy as np

def valid(w,risk,act):
    h=[(w>>k)&1 for k in risk];u=[(w>>(2*i))&1 for i in range(4)]
    return not any(a and h[a-1] for a in act) and sum(u[a-1] for a in act if a)==2*max(x*(1-y) for x,y in zip(u,h))

def shape(tree):
    if tree[0]=='act':return tree[1:3]
    return [tree[1],shape(tree[2]),shape(tree[3])]

def case(row):
    r=row['assignment'];tree=shape(row['tree']);physical=exact_physical_weights()
    W=np.arange(256)
    allowed=np.array([[valid(w,r,a) for a in pairs] for w in range(256)])
    ids={};groups={};nodes={}
    def register(t,p):
        if len(t)==2:
            ids[p]=pairs.index(tuple(t));return
        nodes[p]=t[0];register(t[1],p+'0');register(t[2],p+'1')
    register(tree,'')
    def path(w,edit='',replace=None):
        p='';t=tree
        while len(t)==3:
            i=replace if p==edit and replace is not None else t[0]
            v=(w>>i)&1;p+=str(v);t=t[1+v]
        return p
    paths=[path(w) for w in range(256)]
    for w,p in enumerate(paths):groups.setdefault(p,[]).append(w)
    suite=[];replacements={};faults=0;repaired=0
    for p,ws in groups.items():
        cover={0:()}
        for w in ws:
            mask=sum(1<<i for i,x in enumerate(allowed[w]) if not x)
            for key,seq in list(cover.items()):
                new=key|mask
                if new not in cover or len(seq)+1<len(cover[new]):cover[new]=(*seq,w)
        cases=cover[max(cover)];suite.extend(cases)
        for i in range(15):
            bad=not allowed[ws,i].all()
            detected=any(not allowed[w,i] for w in cases)
            assert detected==bad
            if detected:
                faults+=1
                patch=next(j for j in range(15) if all(allowed[w,j] for w in cases))
                # Patched service dispatch executes on every compatible panel.
                assert allowed[ws,patch].all()
                replacements[p]=pairs[patch];repaired+=1
    # The same finite tests are tried on changes to the experimental instructions.
    changed=missed=phys=physmiss=0
    for p,i in nodes.items():
        for alt in range(8):
            if alt==i:continue
            dispatch=[ids[path(w,p,alt)] for w in range(256)]
            bad=~allowed[W,dispatch]
            if bad.any():
                changed+=1;fail=not bad[suite].any()
                missed+=int(fail);real=bool(physical[bad].sum())
                phys+=int(real);physmiss+=int(real and fail)
    return dict(pair=r,suite=suite,invalid=faults,patched=repaired,example_patches=replacements,
                changed_probe=changed,escaped=missed,physical_invalid=phys,physical_escaped=physmiss)
if __name__=='__main__':
    rows=json.loads((base/'results.json').read_text())
    print(json.dumps([case(r) for r in rows],indent=1))
