"""Voluntary instrument lending and the frontier of four adaptive site reads."""
import json,sys
from itertools import combinations,product
from pathlib import Path
import numpy as np
from scipy.optimize import linprog
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'cycle-275'))
import pooling as lab

worlds=np.arange(256)
branches=list(product(range(2),repeat=2))
def states(depth):
    return [(sum(1<<i for i in sites),sum(b<<i for i,b in zip(sites,bits)))
            for sites in combinations(range(8),depth) for bits in product(range(2),repeat=depth)]
levels=[states(d) for d in range(5)]
edges=[]
for layer,children in zip(levels,levels[1:]):
    index={s:i for i,s in enumerate(children)}
    edges.append(np.array([[[index[m|1<<i,v],index[m|1<<i,v|1<<i]] for i in range(8) if not (m>>i)&1] for m,v in layer]))
matches=np.array([(worlds&m)==v for m,v in levels[-1]])
def leaves(rec):
    q=matches*rec['q'];r=matches*rec['r']
    ones=q@lab.TABLES
    guess=ones>q.sum(axis=1)[:,None]/2+1e-13
    def correct(weights,ones):
        return np.where(guess,ones,weights.sum(axis=1)[:,None]-ones)/4
    return np.stack((correct(q,ones),correct(r,r@lab.TABLES)))
def best(leaf,x,y,compile_tree=False):
    # leaf columns are fitted founder, beneficiary, deployed founder, beneficiary.
    v=leaf
    steps=[]
    for edge in reversed(edges):
        children=v[edge].sum(axis=2)
        pick=(x*children[:,:,0]+y*children[:,:,1]).argmax(axis=1)
        if compile_tree:steps.append(pick)
        v=children[np.arange(len(pick)),pick]
    if not compile_tree:return v[0]
    nodes=[0];code=[]
    for depth,choices in enumerate(reversed(steps)):
        more=[]
        for node in nodes:
            mask,_=levels[depth][node]
            choice=choices[node]
            site=[i for i in range(8) if not (mask>>i)&1][choice]
            code.append(site);more.extend(edges[depth][node,choice])
        nodes=more
    return code

def replay(code,rec,sites,others):
    node=np.zeros(256,dtype=int)
    for depth in range(4):
        read=np.asarray(code)[node]
        node=2*node+1+((worlds>>read)&1)
    scores=np.zeros(4)
    for terminal in np.unique(node):
        keep=node==terminal
        guess=rec['q'][keep]@lab.TABLES[keep]>rec['q'][keep].sum()/2+1e-13
        correct=lab.TABLES[keep]==guess
        for e,distribution in enumerate((rec['q'],rec['r'])):
            for party,ids in enumerate((sites,others)):
                scores[2*e+party]+=distribution[keep]@correct[:,ids].sum(axis=1)/4
    return scores

def baseline_code(rec,lead,sites,others):
    t,i,k=lead
    ans=[t,i,k];last=[]
    for y,z in product(range(2),repeat=2):
        mask=(lab.TABLES[:,t]==y)&(lab.TABLES[:,[i,k][y]]==z)
        if not mask.any():
            ans.append(0);last.extend([0,0]);continue
        m,_=rec['cells'][mask.tobytes()]
        a=m[:,sites].sum(axis=1);b=m[:,others].sum(axis=1)
        ties=np.flatnonzero(b>=b.max()-1e-12)
        pick=ties[a[ties].argmax()]
        first,ifzero,ifone=map(int,lab.routes[pick])
        ans.append(first);last.extend([ifzero,ifone])
    return ans+last

def solve(data,raw,row):
    sites=row['sites'];others=sorted(set(range(8))-set(sites))
    solo=np.zeros((2,2));actual=solo.copy()
    for s,ss in enumerate((sites,others)):
        for bit in range(2):
            rec=data[(bit,None) if s==0 else (None,bit)]
            vals=lab.route_scores(rec['fit'])[:,ss].sum(axis=1)
            k=vals.argmax()
            solo[s,bit]=vals[k];actual[s,bit]=lab.route_scores(rec['test'])[k,ss].sum()
    fitmass=np.array([data[b]['p'] for b in branches])
    realmass=np.array([data[b]['t'] for b in branches])
    leaf=[np.stack([a[e][:,ss].sum(axis=1) for e in range(2) for ss in (sites,others)],axis=1) for a in raw]
    stationary=[a.reshape(70,16,4).sum(axis=1) for a in leaf]
    idx=list(combinations(range(8),4)).index(tuple(sites))
    private=np.array([s[idx] for s in stationary])
    assert np.allclose(private[:,[0,2]],1)
    def interim(vals,mass):
        return np.array([[(vals[which,s]@mass[which])/sum(mass[which]) for bit in range(2)
                          for which in [[k for k,b in enumerate(branches) if b[s]==bit]]] for s in range(2)])
    # Demand the actual fitted gains from T2-275 on both beneficiary signals.
    target=solo[1]+np.array(row['sequential'])[1]
    cards=[list(s.copy()) for s in stationary]
    # Include the previous adaptive construction as a feasible starting column.
    for b,rec,cols in zip(branches,[data[b] for b in branches],cards):
        f,t,_=lab.sequential(rec,[sites,others]);cols.append(np.r_[f,t])
    stat_only=None
    weights=[[] for _ in branches]
    def optimize(cols,target):
        sizes=list(map(len,cols));n=sum(sizes)
        obj=np.zeros(n);A=np.zeros((4,n));eq=np.zeros((4,n))
        pos=0
        for k,block in enumerate(cols):
            x,y=branches[k];sl=slice(pos,pos+len(block));u=np.asarray(block)
            eq[k,sl]=1
            obj[sl]=-fitmass[k]*u[:,0]
            A[x,sl]=-fitmass[k]*u[:,0]
            A[2+y,sl]=-fitmass[k]*u[:,1]
            pos+=len(block)
        rhs=-np.array([solo[0,i]*sum(fitmass[k] for k,b in enumerate(branches) if b[0]==i) for i in range(2)]+
                      [target[i]*sum(fitmass[k] for k,b in enumerate(branches) if b[1]==i) for i in range(2)])
        sol=linprog(obj,A_ub=A,b_ub=rhs,A_eq=eq,b_eq=np.ones(4),bounds=(0,None),method='highs')
        if sol.status==2:return None
        assert sol.success
        return sol
    fixed=optimize(stationary,target)
    if fixed is not None:stat_only=-fixed.fun
    for it in range(64):
        sol=optimize(cards,target);assert sol is not None
        prices=-sol.ineqlin.marginals
        improvements=[]
        generated=[]
        for k,(x,y) in enumerate(branches):
            w=[1+prices[x],prices[2+y]]
            point=best(leaf[k],*w)
            improvements.append(fitmass[k]*(point[:2]@w)+sol.eqlin.marginals[k])
            generated.append(point)
        if max(improvements)<1e-9:break
        for k in range(4):
            if improvements[k]>1e-9:
                cards[k].append(generated[k])
                x,y=branches[k];weights[k].append((1+prices[x],prices[2+y]))
    else:raise RuntimeError('column generation did not converge')
    vals=[];pos=0
    packets=[]
    allsites=list(combinations(range(8),4))
    for k,block in enumerate(cards):
        rec=data[branches[k]]
        parts=[]
        for n,mass in enumerate(sol.x[pos:pos+len(block)]):
            if mass<=1e-11:continue
            if n<70:code=[site for depth,site in enumerate(allsites[n]) for _ in range(2**depth)]
            elif n==70:code=baseline_code(rec,row['leaders'][k],sites,others)
            else:code=best(leaf[k],*weights[k][n-71],compile_tree=True)
            assert np.allclose(replay(code,rec,sites,others),block[n],rtol=0,atol=1e-10)
            parts.append(dict(probability=mass,program=code))
        packets.append(parts)
        vals.append(sol.x[pos:pos+len(block)]@np.asarray(block));pos+=len(block)
    vals=np.array(vals)
    fitted=interim(vals,fitmass);deployed=interim(vals[:,2:],realmass)
    assert np.min(fitted[1]-target)>-1e-8
    return dict(sites=sites,packets=packets,private=(interim(private,fitmass)-solo).tolist(),
                private_test=(interim(private[:,2:],realmass)-actual).tolist(),static=stat_only,
                baseline=float(sum((solo[0]+np.array(row['sequential'])[0])*[data[(b,None)]['p'] for b in range(2)])),
                optimum=-sol.fun,iterations=it+1,dual_gap_bound=sum(max(0,g) for g in improvements),
                gains=(fitted-solo).tolist(),deployment=(deployed-actual).tolist())
def run():
    models=np.array([lab.prob(lab.calibrated(n,17001+n)) for n in range(2)])
    actual=np.array([lab.prob(lab.truth(t)) for t in [[170,204,136,240],[240,160,192,204]]])
    data=lab.build(models,actual,lab.calibration(models))
    raw=[leaves(data[b]) for b in branches]
    rows=json.loads((HERE.parent/'cycle-275/results.json').read_text())['rows']
    return [solve(data,raw,r) for r in rows]
if __name__=='__main__':
    (HERE/'results.json').write_text(json.dumps(run()))
