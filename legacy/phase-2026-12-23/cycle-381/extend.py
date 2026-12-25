"""Cover the escaped scientific-instruction faults, then execute a repaired update."""
import json,copy
import numpy as np
from redesign import base,shape,valid,pairs
from validate import exact_physical_weights
def execute(t,w):
    while len(t)==3:t=t[1+((w>>t[0])&1)]
    return tuple(t)
def edits(t,p=()):
    if len(t)==2:return [(p,list(a)) for a in pairs if list(a)!=t]
    return ([(p,[i,t[1],t[2]]) for i in range(8) if i!=t[0]]
            +edits(t[1],p+(1,))+edits(t[2],p+(2,)))
def write(t,p,sub):
    if not p:return sub
    root=list(t);root[p[0]]=write(t[p[0]],p[1:],sub)
    return root
def run(row,prior):
    tree=shape(row['tree']);r=row['assignment']
    ok={a:np.array([valid(w,r,a) for w in range(256)]) for a in pairs}
    programs=[];violations=[]
    for p,sub in edits(tree):
        mutant=write(tree,p,sub)
        bad=np.array([not ok[execute(mutant,w)][w] for w in range(256)])
        if bad.any():programs.append((p,mutant));violations.append(bad)
    V=np.array(violations)
    suite=prior['suite'].copy();missing=~V[:,suite].any(axis=1);example=None
    if missing.any():
        i=int(np.flatnonzero(missing)[0]);p,mutant=programs[i]
        w=int(np.flatnonzero(V[i])[0])
        # Diagnosis is a real dispatch input. Exercise damaged post-update code before repair.
        before=execute(mutant,w);assert not valid(w,r,before)
        t=tree
        for k in p:t=t[k]
        replacement=write(mutant,p,copy.deepcopy(t))
        assert all(valid(v,r,execute(replacement,v)) for v in range(256))
        example=dict(path=p,panel=w,before=before,after=execute(replacement,w))
    while missing.any():
        w=int(V[missing].sum(axis=0).argmax())
        suite.append(w);missing &= ~V[:,w]
    assert V[:,suite].any(axis=1).all()
    return dict(assignment=r,extra=len(suite)-len(prior['suite']),suite=suite,checked=len(V),example=example)
if __name__=='__main__':
    sources=json.loads((base/'results.json').read_text())
    prior=json.loads((base/'repairs.json').read_text())
    print(json.dumps([run(a,b) for a,b in zip(sources,prior)],indent=1))
