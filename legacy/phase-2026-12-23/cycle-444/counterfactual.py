"""Sharp behavioral-log bounds and all-constructor robust redesign."""
from pathlib import Path
from itertools import product
import sys,json
import numpy as np
from scipy.optimize import linprog
sys.path.insert(0,str(Path(__file__).resolve().parent.parent/'cycle-443'))
from team import ENC,ACT,COST,receiver,physical,laws,TABLES,features
HERE=Path(__file__).resolve().parent
prev=json.loads((HERE.parent/'cycle-443'/'scientists.json').read_text())


def state_space(rot):
    return features(rot),laws[1],np.arange(256)


def archive(e,code,data,full=False):
    x,ns,_=data
    labels=[]
    for s,row in zip(x,ns):
        z=s+e[s+2];i=code['first']
        trace=[int(s)]
        if i>=0:
            y=int(z+row[i]+4);trace+=[i,y]
            if code['again'][y]:trace+=[1-i,int(z+row[1-i]+4)]
        if full:trace+=list(row)
        labels.append(tuple(trace))
    keys=sorted(set(labels))
    return np.array([keys.index(t) for t in labels])


def cell_bounds(diff,cell,m):
    return np.array([sum(m[j]*f(diff[cell==j]) for j in range(len(m))) for f in (min,max)])


def best_plans(q,data):
    """Private team best replies for every encoder; no hidden generating-law argument."""
    out=[]
    for e in ENC:
        r=receiver(e,data,q,0)
        cost=physical(e,r,data)[:,0]
        out.append((q@cost,cost,e,r))
    return out


def robust(rot):
    data,true,idx=state_space(rot)
    h=prev['child'][rot]['local_H']
    # Tag ids are known to the compiler, but only cell frequencies, never generating probabilities.
    cell=archive(h['enc'],h['code'],data)
    m=np.bincount(cell,weights=true)
    groups=(cell[:,None]==np.arange(len(m))).T.astype(float)
    old=physical(h['enc'],h['code'],data)[:,0]
    assert np.allclose(cell_bounds(old,cell,m),true@old)
    dataset=[];differences=[]
    def add(cost,e,r):
        diff=old-cost
        if any(np.array_equal(d,diff) for d in differences):return
        dataset.append((e,r));differences.append(diff)
    add(old,h['enc'],h['code'])
    q=m[cell]/groups.sum(axis=1)[cell]
    it=0
    while True:
        it+=1
        replies=best_plans(q,data)
        oracle=q@old-min(a[0] for a in replies)
        if it>1 and oracle-dual.fun<2e-8:break
        # Add multiple best decoders obtained at this candidate physical law.
        for _,cost,e,r in sorted(replies,key=lambda a:a[0])[:15]:add(cost,e,r)
        d=np.array(differences)
        dual=linprog(np.r_[np.zeros(len(q)),1],A_ub=np.column_stack((d,-np.ones(len(d)))),
            b_ub=np.zeros(len(d)),A_eq=np.column_stack((groups,np.zeros(len(m)))),
            b_eq=m,bounds=[(0,None)]*len(q)+[(None,None)])
        assert dual.success
        q=np.maximum(dual.x[:-1],0)
        assert it<500
    weights=-dual.ineqlin.marginals
    mix=weights@np.array(differences)
    cert=cell_bounds(mix,cell,m)
    assert abs(cert[0]-dual.fun)<1e-7 and abs(q@mix-cert[0])<1e-7
    improved=prev['child'][rot]['P']
    diff=old-physical(improved['enc'],improved['code'],data)[:,0]
    # Separate all-private full-information optimum from demonstrably implementable gains.
    support=[dict(weight=float(w),enc=e,decoder=r) for w,(e,r) in zip(weights,dataset) if w>1e-10]
    print(rot,'cells',len(m),'iterations',it,'known optimal plan bounds',cell_bounds(diff,cell,m),
          'robust',cert,'true gain',true@mix,'mix',len(support),'oracle gap',oracle-cert[0],flush=True)
    return dict(rot=rot,cells=cell.tolist(),mass=m.tolist(),least_law=q.tolist(),support=support,
                old=h,cert=cert.tolist(),true_gain=float(true@mix))

if __name__=='__main__':
    rows=[robust(rot) for rot in (4,6)]
    (HERE/'successors.json').write_text(json.dumps(rows,separators=(',',':')))
