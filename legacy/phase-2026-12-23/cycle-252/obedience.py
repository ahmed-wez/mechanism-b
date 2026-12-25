"""Statewise private obedience and the minimum probability of a regime reading."""
import json
from pathlib import Path
from itertools import product

import numpy as np
from scipy.optimize import linprog

def deviations(game):
    n=len(game)
    result=[]
    for k in range(2):
        for a,b in product(range(n),repeat=2):
            if a==b:continue
            gain=np.zeros((n,n))
            if k==0:gain[a,:]=game[b,:,0]-game[a,:,0]
            else:gain[:,a]=game[:,b,1]-game[:,a,1]
            result.append(gain.ravel())
    return np.array(result)

def solve(c,ineq,cap,eq,rhs):
    return linprog(c,A_ub=ineq,b_ub=cap,A_eq=eq,b_eq=rhs,bounds=(0,None),method='highs')

def transport(games):
    n=games[0].shape[0];m=n*n
    dev=[deviations(g) for g in games];I=np.eye(m);Z=np.zeros_like(I)
    # p0,p1 are the joint recommendations by state. z is their common submass.
    ub=np.vstack([np.block([dev[0],np.zeros((len(dev[0]),2*m))]),
                  np.block([np.zeros_like(dev[1]),dev[1],np.zeros_like(dev[1])]),
                  np.block([-I,Z,I]),np.block([Z,-I,I])])
    eq=np.repeat([[1.,0.,0.],[0.,1.,0.]],m,axis=1)
    fit=solve(np.repeat([0.,0.,-1.],m),ub,np.zeros(len(ub)),eq,[1,1])
    assert fit.success
    p0,p1,z=fit.x.reshape(3,m)
    distance=.5*np.abs(p0-p1).sum()
    assert np.isclose(distance,1-z.sum()) and np.max(ub@fit.x)<1e-8
    profile=[]
    for i,g in enumerate(games):
        deviations_i=dev[i]
        extrema=[]
        for sign in (1,-1):
            opt=solve(sign*g[:,:,2].ravel(),deviations_i,np.zeros(len(deviations_i)),[np.ones(m)],[1])
            assert opt.success
            extrema.append(float(sign*opt.fun))
        pure=[(a+1,b+1) for a,b in product(range(n),repeat=2)
              if g[a,b,0]>=max(g[:,b,0])-1e-10 and g[a,b,1]>=max(g[a,:,1])-1e-10]
        profile.append(dict(pure=pure,impasse_range=extrema,
                            unrestricted_min=float(g[:,:,2].min()),
                            at_max_overlap=([p0,p1][i]@g.reshape(m,3)).tolist()))
    # Independent minimum-TV LP using all eventwise absolute differences.
    ub2=np.vstack([ub[:len(dev[0])+len(dev[1])],np.block([I,-I,-I]),np.block([-I,I,-I])])
    tv=solve(np.repeat([0.,0.,.5],m),ub2,np.zeros(len(ub2)),eq,[1,1])
    assert tv.success and np.isclose(distance,tv.fun)
    return dict(min_read=float(distance),states=profile,joint=[p0.tolist(),p1.tolist()])

def cession(g,side):
    n=len(g);m=n*n
    changed=g.copy()
    changed[:,:,side]=-g[:,:,2]
    dev=deviations(changed)
    bounds=[]
    for j in [side,2]:
        vals=[]
        for sign in (1,-1):
            opt=solve(sign*g[:,:,j].ravel(),dev,np.zeros(len(dev)),[np.ones(m)],[1])
            assert opt.success
            vals.append(float(sign*opt.fun))
        bounds.append(vals)
    # Each publicly committed lottery is followed by a best responding opponent.
    # Ties favor the founder in this upper benchmark.
    v=g if side==0 else g.transpose(1,0,2)
    values=[]
    for b in range(n):
        constraints=(v[:,:,1-side]-v[:,b:b+1,1-side]).T
        fit=solve(-v[:,b,side],constraints,np.zeros(n),[np.ones(n)],[1])
        if fit.success:values.append(-float(fit.fun))
    # Also test robust pure commitments, without favorable tie assumptions.
    pure=[]
    for row in v:
        responses=np.isclose(row[:,1-side],row[:,1-side].max(),atol=1e-10,rtol=0)
        pure.append(float(row[responses,side].min()))
    follower_constraints=dev[:n*(n-1)] if side==1 else dev[n*(n-1):]
    upper=solve(-g[:,:,side].ravel(),follower_constraints,np.zeros(len(follower_constraints)),
                [np.ones(m)],[1])
    assert upper.success and np.isclose(-upper.fun,max(values)) and np.isclose(max(pure),max(values))
    return dict(all_successor_upper=-float(upper.fun),founder_range=bounds[0],impasse_range=bounds[1],best_observable_lottery=max(values),
                best_pure_guarantee=max(pure),best_pure_rank=int(np.argmax(pure))+1)

if __name__=='__main__':
    path=Path(__file__).resolve().parents[1]/'cycle-251'/'results.json'
    games=np.array(json.loads(path.read_text())['games'])
    out={str(n):transport(games[:,:n,:n,:]) for n in [5,6]}
    out['cession']=[[cession(g,s) for s in [0,1]] for g in games]
    print(json.dumps(out,indent=2))
