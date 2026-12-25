"""Exact finite-policy representation, floating-point LP, and behavioral replay."""
import sys,json
from pathlib import Path
import numpy as np
from scipy.optimize import linprog
from scipy.sparse import coo_matrix
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'cycle-259'))
from divergence import exact_physical_weights,requests

def run(sensor, identify=False):
    mass=exact_physical_weights()
    mass=mass/mass.sum()
    worlds=np.flatnonzero(mass)
    # Private side observation is the physical reading at the specified sensor site.
    types=(worlds>>sensor)%2
    p=np.bincount(types,weights=mass[worlds])
    nvar=0
    rows=[]
    rhs=[]
    pay=[]
    blind_pay=[]
    guesses={}
    nodes={}
    def node(report,sites,answers,parent):
        nonlocal nvar
        choices={}
        row={}
        if parent is not None:
            row[parent]=-1
        for site in range(8):
            if site in sites:
                continue
            idx=nvar
            nvar+=1
            choices[site]=idx
            row[idx]=1
            pay.append(np.zeros((2,2)))
            blind_pay.append(np.zeros((2,2)))
        rows.append(row)
        rhs.append(float(parent is None))
        nodes[report,sites,answers]=choices
        for site,idx in choices.items():
            nxt=sites+(site,)
            for bit in range(2):
                obs=answers+(bit,)
                compatible=[int(w) for w in worlds if all((w>>s)&1==v for s,v in zip(nxt,obs))]
                if not compatible:
                    continue
                if len(nxt)<3:
                    node(report,nxt,obs,idx)
                else:
                    measured=dict(zip(nxt,obs))
                    effects={(s^j,measured[s]) for s in nxt for j in nxt if s<j and
                             s^j in (1,2,4) and measured[s]!=measured[j]}
                    group=[w for w in compatible if (w>>sensor)%2==report]
                    guess=max(group or compatible,key=lambda w:mass[w])
                    blind_guess=max(compatible,key=lambda w:mass[w])
                    guesses[report,nxt,obs]=guess,blind_guess
                    for w in compatible:
                        t=(w>>sensor)%2
                        for data,g in [(pay,guess),(blind_pay,blind_guess)]:
                            data[idx][t]+=mass[w]/p[t]*np.array([w==g if identify else (2,0) in effects,(4,t) in effects])
    blocks=[]
    for r in (0,1):
        start=nvar
        node(r,(),(),None)
        blocks.append(slice(start,nvar))
    pay=np.array(pay)
    rr,cc,v=zip(*[(i,j,value) for i,row in enumerate(rows) for j,value in row.items()])
    eq=coo_matrix((v,(rr,cc)),shape=(len(rows),nvar)).tocsr()
    margins=np.zeros((2,nvar))
    for t in (0,1):
        for r,block in enumerate(blocks):
            margins[t,block]=(1 if t==r else -1)*pay[block,t,1]
    def fit(name,who,blind=False,ic=False,truth_margin=0, reservation=None):
        objective=np.zeros(nvar)
        for r,b in enumerate(blocks):
            objective[b]=pay[b,r,who]*p[r] if not blind else np.array(blind_pay)[b,:,who]@p*.5
        bounds_rows=list(-margins) if ic else []
        bounds_rhs=[-truth_margin]*2 if ic else []
        if reservation is not None:
            for t,b in enumerate(blocks):
                service=np.zeros(nvar)
                service[b]=-pay[b,t,1]
                bounds_rows.append(service)
                bounds_rhs.append(-reservation[t])
        res=linprog(-objective,A_eq=eq,b_eq=rhs,A_ub=bounds_rows or None,
                    b_ub=bounds_rhs or None,bounds=(0,1),method='highs')
        if not res.success:
            assert res.status==2
            return dict(infeasible=True)
        if not blind:
            secondary=np.zeros(nvar)
            for r,b in enumerate(blocks):
                secondary[b]=pay[b,r,1-who]*p[r]
            best=-res.fun
            res=linprog(-secondary,A_eq=eq,b_eq=rhs,A_ub=bounds_rows+[-objective],
                        b_ub=bounds_rhs+[-best],bounds=(0,1),method='highs')
            assert res.success,res.message
        else:
            best=-res.fun
        x=res.x.copy()
        if blind:
            x[blocks[1]]=x[blocks[0]]
        # Independently traverse normalized behavioral actions under every actual world.
        values=np.zeros((2,2,2))
        for w in worlds:
            w=int(w)
            t=(w>>sensor)%2
            def visit(r,sites,answers,prob):
                if len(sites)==3:
                    pairs=set()
                    for a in sites:
                        for d in (1,2,4):
                            b=a^d
                            if b in sites and a<b and ((w>>a)^(w>>b))&1:
                                pairs.add((d,(w>>a)&1))
                    guess=guesses[r,sites,answers][int(blind)]
                    values[t,r]+=prob*mass[w]/p[t]*np.array([w==guess if identify else (2,0) in pairs,(4,t) in pairs])
                    return
                actions=nodes[r,sites,answers]
                denom=sum(x[i] for i in actions.values())
                assert denom>0
                for s,i in actions.items():
                    if x[i]>1e-12:
                        visit(r,sites+(s,),answers+((w>>s)&1,),prob*x[i]/denom)
            for r in (0,1):
                visit(r,(),(),1.)
        assert np.allclose(values[:,0,1]*[1,-1]+values[:,1,1]*[-1,1],margins@x)
        true=p@values[[0,1],[0,1]]
        assert abs(true[who]-best)<1e-8
        return dict(truth=true.tolist(),gains=(margins@x).tolist(),by_type_report=values.tolist())
    best_service=fit('own',1)
    outside=[best_service['by_type_report'][t][t][1] for t in range(2)]
    return dict(reservation=outside,voluntary=fit('voluntary',0,ic=True,reservation=outside),
                sensor=sensor,identify=identify,private_prior=p.tolist(),actions=nvar,flow_constraints=len(rows),
                blind=fit('blind',0,blind=True),trusted_private=fit('trusted',0),
                beneficiary=fit('beneficiary',1,ic=True),delegated=fit('delegated',0,ic=True),
                strict=fit('strict',0,ic=True,truth_margin=.01))
if __name__=='__main__':
    print(json.dumps([run(i,m) for m in (False,True) for i in range(8)],indent=2))
