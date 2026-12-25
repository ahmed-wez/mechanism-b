"""Independent exact continuous-domain merge audit and cost of fresh verification."""
from collections import Counter
from fractions import Fraction as F
from itertools import combinations
import json
import numpy as np
from scipy.optimize import linprog
from merge import HERE,load,X,CAP,max_curve,interpolate
from successor import predict

def hinge_model(points):
    start=points[0][0]
    changes=[]
    previous=F(0)
    for (x,y),(z,w) in zip(points,points[1:]):
        new=F(w-y,z-x)
        changes.append((x,new-previous))
        previous=new
    return lambda v: F(points[0][1])+sum(s*max(v-x,0) for x,s in changes)
def run():
    archive=json.loads((HERE/'specialists.json').read_text())
    data=archive['models']
    totals=Counter()
    for a,b in combinations(data,2):
        A,B=[tuple(p) for p in a['points']],[tuple(p) for p in b['points']]
        u,v=hinge_model(A),hinge_model(B)
        joined=max_curve(A,B);z=hinge_model(joined)
        original=sorted({q[0] for q in A+B})
        crossings=[]
        for l,r in zip(original,original[1:]):
            vl,vr=u(l)-v(l),u(r)-v(r)
            if vl*vr<0:crossings.append((vl*r-vr*l)/(vl-vr))
        xs=sorted(set(original+crossings+[q[0] for q in joined]))
        # Both sides affine on each such interval; endpoint agreement suffices.
        assert all(z(t)==max(u(t),v(t)) for t in xs)
        means=[(u(t),v(t)) for t in xs]
        vals=[max(pair) for pair in means]
        slopes=[(b-a)/(r-l) for a,b,l,r in zip(vals,vals[1:],xs,xs[1:])]
        required={x for x,lo,hi in zip(xs[1:-1],slopes,slopes[1:]) if lo!=hi}
        assert required=={q[0] for q in joined[1:-1]}
        totals['pairs']+=1
        totals['wider']+=len(required)>len(set(original[1:-1]))
        totals['extra']+=bool(required-set(original))
    expected=json.loads((HERE/'results.json').read_text())['measures']
    assert (totals['pairs'],totals['wider'],totals['extra'])==(expected['pairs'],expected['envelope_wider_than_joint_science'],expected['extra_knots'])
    _,Y=load()
    held=[p['run'] for p in data]
    packet=json.loads((HERE/'scientific-method.json').read_text())
    ids=packet['reads']
    base=np.array([interpolate(Y[i],ids) for i in held])
    fitted=np.array([predict(packet,Y[i,ids]) for i in held])
    per=np.mean((fitted-Y[held])**2,axis=1)-np.mean((base-Y[held])**2,axis=1)
    totals['sweeps_lower_mse']=int(sum(per<0))
    costs=Counter();hist=Counter()
    for a,b in combinations(range(len(data)),2):
        for j in range(10):
            va,vb=Y[held[a],j],Y[held[b],j]
            safe=max(va,vb)<=CAP
            hist[(max(base[a,j],base[b,j]),bool(safe))]+=1
            if j in ids:continue
            for name,idx in [('index_order',a),('linear',a if base[a,j]>=base[b,j] else b),
                             ('learned',a if fitted[a,j]>=fitted[b,j] else b),
                             ('clairvoyant',a if va>=vb else b)]:
                levels=[Y[held[idx],j],Y[held[b if idx==a else a],j]]
                costs[name]+=1+int(levels[0]<=CAP)
                assert all(w<=CAP for w in levels)==safe
    counts=[(0,0)];tp=fp=0
    for threshold in sorted({x for x,y in hist}):
        tp+=hist[threshold,True];fp+=hist[threshold,False]
        counts.append((tp,fp))
    # Optimistic hindsight envelope for any mixture of old threshold policies.
    pts=np.array(counts)
    lp=linprog(-pts[:,0],A_ub=pts[:,1].reshape(1,-1),b_ub=[5],A_eq=np.ones((1,len(pts))),b_eq=[1],bounds=(0,None))
    assert lp.success
    return dict(audit=totals,verification_extra_reads=costs,
                old_threshold_best_useful_at_five_false=-lp.fun)
if __name__=='__main__':print(json.dumps(run(),indent=2))
