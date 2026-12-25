"""Transfer conditional risk vectors and physically replay each compiled successor."""
import json
from itertools import product
import numpy as np
from scipy.optimize import linprog
from science import HERE,COST,TABLES,laws


def upgrade(t, parent):
    y=TABLES[:,t].astype(bool)
    branches=[]
    for plan,w in parent:
        first=plan[0]
        for o in ((0,1) if first>=0 else (0,)):
            old=plan[o+1][1] if first>=0 else plan[1]
            mask=TABLES[:,first]==o if first>=0 else np.ones(len(y),dtype=bool)
            mass=laws@mask; valid=mass>1e-12
            options=[(-1,b,b) for b in (0,1)]
            options += [(j,b,1-b) for j in range(8) if j not in (first,t) for b in (0,1)]
            losses=[]
            for j,b,c in options:
                action=np.full(len(y),b) if j<0 else np.where(TABLES[:,j],c,b)
                losses.append(laws@(mask*(4*((action==1)&~y)+((action==0)&y)+COST*(j>=0))))
            losses=np.array(losses)
            caps=losses[old,valid]/mass[valid]
            cond=losses[:,valid]/mass[valid]
            # Keep all inherited law-specific promises. Optimize mean conditional loss.
            fit=linprog(cond.mean(axis=1),A_ub=cond.T,b_ub=caps,
                        A_eq=[np.ones(len(options))],b_eq=[1])
            assert fit.success
            branches.append(dict(first=first,obs=o,weight=w,ceilings=caps.tolist(),
                program=[(options[j],float(fit.x[j])) for j in np.flatnonzero(fit.x>1e-10)]))
    return branches


def replay(t,branches):
    conditional=np.zeros((256,3))
    for v,table in enumerate(TABLES):
        coverage=0
        for branch in branches:
            first=branch['first']
            if first>=0 and table[first]!=branch['obs']:continue
            for (j,b,c),w in branch['program']:
                a=b if j<0 or not table[j] else c
                prob=w*branch['weight']
                coverage+=prob
                conditional[v]+=prob*np.array([int(a==1 and table[t]==0),
                        int(a==0 and table[t]==1),int(first>=0)+int(j>=0)])
        assert abs(coverage-1)<1e-7
    return laws@conditional


def as_branches(policy):
    for (i,a,b),w in policy:
        if i==-1:
            yield dict(first=-1,obs=0,weight=w,program=[((-1,a,a),1)])
        else:
            for o,z in enumerate((a,b)):
                yield dict(first=i,obs=o,weight=w,program=[(z,1)])


def main():
    records=json.loads((HERE/'controllers.json').read_text())
    children={}
    for t in range(8):
        old=records[f'{t},1']['ancestral']
        children[t]=upgrade(t,old['policy'])
    path=HERE/'successors.json'
    path.write_text(json.dumps(children,indent=1))
    children=json.loads(path.read_text())
    for tag,r in records.items():
        t=int(tag.split(',')[0])
        for key in ('ancestral','replan','private','best_tie'):
            got=replay(t,list(as_branches(r[key]['policy'])))
            assert np.max(np.abs(got-np.array([r[key][f] for f in ('fp','fn','reads')]).T))<1e-7
    for t in range(8):
        old=records[f'{t},1']['ancestral']
        new=replay(t,children[str(t)])
        loss=new@np.array([4,1,COST])
        prior=np.array([old[k] for k in ('fp','fn','reads')]).T@np.array([4,1,COST])
        assert np.all(loss<=prior+1e-7)
        free=records[f'{t},2']['ancestral']['h']
        print(t,'old, promise-preserving upgrade, full redesign',old['h'],loss.max(),free,
              'actual reads',new[:,2].tolist())


if __name__=='__main__':
    main()
