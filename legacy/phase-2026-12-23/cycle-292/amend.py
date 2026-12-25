"""Rebuild tied successors after an issuer changes the physical reference frame."""
from functools import lru_cache
from pathlib import Path
from fractions import Fraction as F
import json,sys
import numpy as np
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'cycle-291'))
from validation import science,package,Scientist,compile_rule,assay,exact_physical_weights,W
pop=np.array([w.bit_count() for w in range(256)])
def evidence(panels):
    funcs=[(i,b) for i in range(-1,8) for b in (0,1)]
    labels=lambda i,b,w: b^(0 if i<0 else (w>>i)&1)
    signatures=[tuple(labels(i,b,w) for w in panels) for i,b in funcs]
    unique=list(dict.fromkeys(signatures))
    @lru_cache(None)
    def tree(group):
        if len(group)==1:return 0,None
        splits=[]
        for k in range(len(panels)):
            x=tuple(j for j in group if unique[j][k]);y=tuple(j for j in group if j not in x)
            if x and y:splits.append((1+max(tree(x)[0],tree(y)[0]),k))
        return min(splits)
    depths=[]
    for sig in signatures:
        group=tuple(range(len(unique)));n=0
        while len(group)>1:
            _,k=tree(group);group=tuple(j for j in group if unique[j][k]==sig[k]);n+=1
        depths.append(n)
    return dict(classes=len(unique),worst=max(depths),depths=depths,panels=panels,
                ambiguous=[[funcs[i] for i,s in enumerate(signatures) if s==t] for t in unique if signatures.count(t)>1])
def prepare(a,j):
    physical=np.array([1+256*a.archive.get(w,0) for w in W],dtype=np.int64)
    model=a.design()
    paths=[assay(model,w) for w in range(256)]
    groups={}
    target=W^(255*((W>>j)&1)) if j>=0 else W
    for m,v,p in sorted({(m,w&m,p) for w,(p,m) in enumerate(paths)}):
        law=physical*((W&m)==v);mass=int(law.sum())
        if not mass:continue
        bit=((target[:,None]>>np.arange(8))&1).T@law
        tie=p^(255*((p>>j)&1)) if j>=0 else p
        pred=sum(1<<i for i in range(8) if 2*bit[i]>mass or 2*bit[i]==mass and tie>>i&1)
        dist=pop[W[:,None]^target]
        renew=(dist<=2)@law
        base=int((20*(8-pop[W^p])-3*m.bit_count())@law)
        groups[m,v]=dict(p=p,decision=pred,mass=mass,renew=renew,
                         cash=base+5*mass*(8-pop))
    return groups,paths,target,physical
def constructors(g,paths,j):
    value=F(0);D=3*sum(x['mass'] for x in g.values())
    for _ in range(64):
        C=R=0;direct={}
        for key,x in g.items():
            acts=[]
            for f,k in [(0,1),(255,2)]:
                act=max(range(256),key=lambda a:(int(x['cash'][a])*value.denominator+int(x['renew'][a^f])*value.numerator,
                                                   a==(x['decision']^f),-a))
                C+=k*int(x['cash'][act]);R+=k*int(x['renew'][act^f]);acts.append(act)
            direct[key]=acts
        nv=F(C,D-R)
        if nv==value:break
        value=nv
    else:raise AssertionError()
    out={k:[] for k in ('faithful','paired','stale','direct')}
    for w,(p,m) in enumerate(paths):
        x=g[m,w&m]['decision']
        _,m2=paths[w^255];y=g[m2,(w^255)&m2]['decision']
        for name,h in [('faithful',0),('paired',255 if j<0 else 0),('stale',255)]:
            out[name].append([((y^h^f) if name!='faithful' and m==m2 and
                              (y^h^f).bit_count()+(x^h^f).bit_count()<(x^f).bit_count()+(y^f).bit_count() else x^f) for f in (0,255)])
        out['direct'].append(direct[m,w&m])
    return {k:np.array(v) for k,v in out.items()}
def score(acts,paths,target,law):
    p,m=np.array(paths).T;c=e=r=0
    for col,f,k in [(0,0,1),(1,255,2)]:
        a=acts[:,col];err=pop[a^target^f]
        c+=k*int((20*(8-pop[p^W])+5*(8-pop[a])-3*pop[m])@law)
        r+=k*int((err<=2)@law);e+=k*int(err@law)
    D=3*int(law.sum());vis=sum(F(r,D)**t for t in range(5))
    return dict(cash5=float(F(c,20*D)*vis),errors=float(F(e,D)),error5=float(F(e,D)*vis),
                life=float(F(c,20*(D-r))) if r<D else 'infinite',exit=1-r/D)
def run():
    prior=json.loads((HERE.parent/'cycle-288/results.json').read_text());old=prior['stages'][-1]
    prev=json.loads((HERE.parent/'cycle-291/results.json').read_text());result=[]
    for r in prev:
        if not r['selected'].endswith('_faithful'):continue
        branch=next(x for x in prior['fresh'] if x['seed']==r['seed'] and x['method']=='uniform_completion')
        log=old['log']+branch['log'];votes=old['votes']
        base,sym,_,d=science(log,votes);assert d==255
        _,updated,_,_=science(log+[(255,w) for w in r['adapt']],votes)
        raw=Scientist()
        for w in r['adapt']:raw.archive[w]=raw.archive.get(w,0)+1
        reset,_=package(raw,d)
        programs={'updated':updated,'symmetric':sym,'reset':reset}
        panels=sorted(set([v for m,v in log if m==255]+r['adapt']))
        ev=evidence(panels)
        studies={}
        for name in sorted({k.split('_')[0] for k in r['ties']}):
            a=programs[name];rows=[]
            for j in range(-1,8):
                g,paths,target,fit=prepare(a,j)
                all_acts=constructors(g,paths,j)
                if j<0:
                    orig=compile_rule(a,d)
                    assert all(tuple(row)==tuple(prev[2:]) for row,prev in zip(all_acts['paired'],orig))
                else:assert np.array_equal(all_acts['faithful'],all_acts['paired'])
                scores={k:{s:score(v,paths,target,law) for s,law in [('fit',fit),('target',exact_physical_weights())]} for k,v in all_acts.items()}
                rows.append(dict(anchor=j,scores=scores,stale_diff=int(np.any(all_acts['stale']!=all_acts['faithful'],axis=1).sum())))
            studies[name]=rows
        result.append(dict(seed=r['seed'],selected=r['selected'],ties=r['ties'],evidence=ev,studies=studies))
    return result
if __name__=='__main__':
    data=run();(HERE/'results.json').write_text(json.dumps(data,indent=2)+'\n')
    for r in data:
        rows=r['studies'][r['selected'].split('_')[0]][1:]
        print(r['seed'],r['evidence']['classes'],r['evidence']['worst'],r['evidence']['ambiguous'],
              [sum(x['scores']['direct'][s]['cash5']>x['scores']['faithful'][s]['cash5'] for x in rows) for s in ('fit','target')])
