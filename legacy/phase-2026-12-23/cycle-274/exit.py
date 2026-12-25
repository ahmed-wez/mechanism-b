"""Voluntary participation with an independently executable scientific outside option."""
from itertools import product,combinations
from pathlib import Path
from fractions import Fraction
import sys,json
import numpy as np
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'cycle-271'))
import new_channel as lab

def evaluate(u,v,h):
    a,b=u
    f,g=v
    plans=[]
    for j,i,k in product(range(8),range(9),range(9)):
        def total(m):return int(m[j,0,i]+m[j,1,k])
        plans.append(dict(route=[j,i,k],a=total(a),b=total(b),f=total(f),g=total(g),
                     regret=int(max(a[j,0])-a[j,0,i]+max(a[j,1])-a[j,1,k]),
                     credible=bool(a[j,0,i]==max(a[j,0]) and a[j,1,k]==max(a[j,1]))))
    outside=max(p['b'] for p in plans)
    upper=max(p['a'] for p in plans)
    acceptable=[p for p in plans if p['b']==outside]
    constrained=max(acceptable,key=lambda p:p['a'])
    private=[p for p in acceptable if p['credible']]
    best_private=max(private,key=lambda p:p['a']) if private else None
    # Independent backward induction with secondary founder tie-breaking.
    full=b.max(axis=2,keepdims=True)
    permitted=np.where(b==full,a,-1)
    tree=permitted.argmax(axis=2)
    j,fit,test=lab.score(u,v,tree)
    assert list(fit)==[constrained['a'],outside]
    assert test.tolist()==[constrained['f'],constrained['g']]
    tree=lab.policy(u,h);j,fit,test=lab.score(u,v,tree)
    w=dict(j=j,fit=fit.tolist(),test=test.tolist(),acceptable=bool(fit[1]==outside))
    # Best among the exact T2-273 selective disclosure family before and
    # after permitting self-service. Measure fit first, deploy separately.
    credible=a==a.max(axis=2,keepdims=True)
    low=np.where(credible,b,np.iinfo(np.int64).max).argmin(axis=2)
    high=np.where(credible,b,-1).argmax(axis=2)
    options=[]
    for k in range(8):
        t=low.copy();t[k]=high[k]
        choices=lab.returns(u,t)
        for i in range(8):
            if i!=k:choices[1,i]=b[i,:,i].sum()
        j=max(range(8),key=lambda i:tuple(reversed(choices[:,i])))
        options.append(dict(offer=k,j=j,a=int(choices[0,j]),b=int(choices[1,j])))
    assert all(p['b']<=outside for p in options)
    return dict(min_private_regret=min(p['regret'] for p in acceptable),outside=outside,upper=upper,delegate=constrained,private=best_private,
                inherited=w,disclosure=max(options,key=lambda p:p['a']),
                any_disclosure=any(p['b']==outside for p in options))
def run():
    model=lab.Scientist()
    priors={'reset':lab.weights(model)}
    for phase in range(2):
        lab.commission(model,phase,17001+phase)
        model,_=model.build()
        priors[['parent','successor'][phase]]=lab.weights(model)
    law=lab.exact_physical_weights()
    priors['physical_oracle_control']=law
    # Exact right-hand perturbations for all integer comparisons of forecast
    # counts and unweighted fitted returns. One unit of primary mass dominates
    # even four times the entire contaminating mass.
    for name in ['reset','successor']:
        noise=priors[name]
        priors['oracle_plus_'+name]=law*(1+4*noise.sum())+noise
    cal,log=lab.calibrate(56)
    rows=json.loads((HERE.parent/'cycle-273/results.json').read_text())['rows']
    output={}
    for key,prior in priors.items():
        fit,test=lab.extended(prior,law,lab.responses[cal[0]],lab.tables(prior,law))
        records=[]
        for r in rows:
            sites=r['sites']
            u,v=lab.utilities(fit,sites),lab.utilities(test,sites)
            record=evaluate(u,v,Fraction(r['weight']))
            forecasts=(2*(prior@lab.TABLES[:,sites])>prior.sum())
            correct=(lab.TABLES[:,sites]==forecasts).sum(axis=1)
            record['no_access']=dict(fit=int(prior@correct),test=int(law@correct))
            # One independent measurement, including the newly calibrated
            # pooled operation, with no access to the recipient's protocol.
            single=[]
            for channel in list(lab.TABLES.T)+[lab.responses[cal[0]]]:
                one=np.zeros(256,dtype=int)
                for z in (0,1):
                    mask=channel==z
                    pred=(2*(prior[mask]@lab.TABLES[mask][:,sites])>prior[mask].sum())
                    one[mask]=(lab.TABLES[mask][:,sites]==pred).sum(axis=1)
                single.append((int(prior@one),int(law@one)))
            pick=max(range(9),key=lambda i:single[i][0])
            record['one_access']=dict(action=pick,fit=single[pick][0],test=single[pick][1])
            if key=='successor':
                assert record['disclosure']['a']==r['disclosure']['fit']
            records.append(dict(sites=sites,**record))
        output[key]=dict(fit_den=int(4*prior.sum()),rows=records)
    return dict(test_den=int(4*law.sum()),reads=len(log),runs=output)
if __name__=='__main__':
    (HERE/'results.json').write_text(json.dumps(run()))
