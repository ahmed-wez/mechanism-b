"""Single live optimizer and a constrained experimental design for a revised commission."""
import sys,json
from pathlib import Path
from itertools import combinations
import numpy as np
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'cycle-455'))
from experiment import I,D,edges,a,base,risk,fit,train,contexts,metrics,update
h=I[-1]
menu=np.array(list(I)+[I[i]+k*I[j] for i,j in combinations(range(D),2) for k in (-1,1)])
def fit_metric(v,residual,delta):
    u=a@v
    numerator=residual*(h@v)-delta*(v@v)
    denom=delta*u*u-residual*(h@a)*u
    if abs(denom)<1e-12:return None
    return float(numerator/denom)
def residual_radius(V):
    return float(np.linalg.norm(h-V.T@np.linalg.solve(V@V.T,V@h)))
def run():
    d=np.random.default_rng(501).normal(size=(D,2));d[-1]*=2
    cov=d@d.T+.12*I
    old=np.random.default_rng(502).multivariate_normal(np.zeros(D),cov,32)
    prior,_,_=train(old)
    prefix=edges[list(min(combinations(range(5),2),key=lambda ix:risk(prior,edges[list(ix)])))]
    triples=[(ix,menu[list(ix)]) for ix in combinations(range(len(menu)),3) if np.linalg.matrix_rank(menu[list(ix)])==3]
    radius=np.array([residual_radius(V) for ix,V in triples]);results=[]
    for name,C,seed in [('familiar',cov,4551),('rotated',np.roll(cov,2,(0,1)),4552)]:
        rng=np.random.default_rng(seed);pilot=rng.multivariate_normal(np.zeros(D),C,32);covfit=pilot.T@pilot/32
        cases=rng.multivariate_normal(np.zeros(D),C,512)
        risks=np.array([risk(covfit,V) for _,V in triples])
        all_best=risks.argmin();joint=np.where(radius<1e-9,risks,np.inf).argmin()
        no_endpoint=np.array([5 not in ix for ix,V in triples])
        indirect=np.where((radius<1e-9)&no_endpoint,risks,np.inf).argmin()
        addon=min((np.vstack([prefix,v]) for v in menu if np.linalg.matrix_rank(np.vstack([prefix,v]))==3),key=lambda V:risk(covfit,V))
        for method,V in [('published',addon),('unconstrained',triples[all_best][1]),('target_observable',triples[joint][1]),('indirect',triples[indirect][1])]:
            pred=(cases@V.T)@fit(covfit,V).T
            physical=pred@contexts.T;actual=cases@contexts.T
            rad=residual_radius(V);r=dict(family=name,method=method,V=V.tolist(),radius=rad,
                 physical_mse=float(np.mean((pred-cases)**2)),fit_risk=float(risk(covfit,V)/D))
            # Exact comparisons for the given amended target; no fabricated rehearsal.
            target=base+.8*a;ys=V@target
            projection=V.T@np.linalg.solve(V@V.T,ys-V@base)
            hidden=h-V.T@np.linalg.solve(V@V.T,V@h)
            delta_radius=np.sqrt(max(0,.8**2-projection@projection))
            r['observed_endpoint_radius']=float(delta_radius*rad)
            center=base[-1]+projection[-1]
            lo,hi=center-delta_radius*rad,center+delta_radius*rad
            if rad>1e-9:
                tlo=base+projection-delta_radius*hidden/rad
                thi=base+projection+delta_radius*hidden/rad
                assert np.allclose(V@tlo,ys) and np.allclose(V@thi,ys)
                assert np.isclose(np.linalg.norm(tlo-base),.8) and np.isclose(np.linalg.norm(thi-base),.8)
            r['ambiguous_routes']=int(((physical+lo*contexts[:,-1]>=0)!=(physical+hi*contexts[:,-1]>=0)).sum())
            coeff=V@a
            alpha=(coeff@(ys-V@base))/(coeff@coeff) if coeff@coeff>1e-12 else None
            r['known_family_alpha']=None if alpha is None else float(alpha)
            if alpha is not None:assert np.allclose(base+alpha*a,target)
            r['metric']=[]
            for c in (0.,1.75,4.):
                M=I+c*np.outer(a,a);state=base.copy();found=None
                for v,y in zip(V,ys):
                    before=state.copy();state=update(state,v,y,M)
                    # Reconstruct pre-state solely from known start and old-grammar
                    # updates until the first new feature (the published path).
                    if method=='published' and abs(a@v)>1e-9:
                        assert np.allclose(before,base)
                        found=fit_metric(v,y-v@base,state[-1]-base[-1])
                limits=None
                if method=='published':
                    assert abs(found-c)<1e-10
                    # On the first 32 new materials only observable signs are supplied.
                    # Their boundaries are thresholds on the hidden scalar score.
                    cut=(-physical[:32]*contexts[:,-1]).ravel()
                    code=(state[-1]>=cut)
                    rlow=max(cut[code],default=-np.inf)
                    rhigh=min(cut[~code],default=np.inf)
                    def read(cc):
                        return update(base,V[-1],ys[-1],I+cc*np.outer(a,a))[-1]
                    endpoints=sorted([read(0),read(4)])
                    lower=max(rlow,endpoints[0]);upper=min(rhigh,endpoints[1])
                    limits=sorted([fit_metric(V[-1],ys[-1]-V[-1]@base,z-base[-1]) for z in (lower,upper)])
                    assert limits[0]-1e-8<=c<=limits[1]+1e-8
                def scores(weight):
                    act=np.where(physical+weight*contexts[:,-1]>=0,1,-1)
                    ideal=np.where(physical+target[-1]*contexts[:,-1]>=0,1,-1)
                    return [int((act!=ideal).sum()),float(np.mean(act*(actual+target[-1]*contexts[:,-1]))),float(np.mean(act*actual))]
                projected=base+V.T@np.linalg.solve(V@V.T,ys-V@base)
                r['metric'].append(dict(true=c,identified=found,action_only_interval=limits,copied=scores(state[-1]),direct=scores(projected[-1]),ideal=scores(target[-1]),private=scores(0)))
            results.append(r)
    print('full rank triples',len(triples),'target observable',int((radius<1e-9).sum()))
    for r in results:
        m=r['metric'][-1]
        print(r['family'],r['method'],'MSE',round(r['physical_mse'],5),'radius',round(r['radius'],5),'clone / direct mistakes',m['copied'][0],m['direct'][0], 'ideal vs private yield',round(m['ideal'][2],4),round(m['private'][2],4))
    (HERE/'results.json').write_text(json.dumps(results,indent=2))
if __name__=='__main__':run()
