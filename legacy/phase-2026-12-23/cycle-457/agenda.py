"""Founder's first instrument, successor's optimal residual research, and physical payoffs."""
from pathlib import Path
import sys,json
from itertools import combinations
import numpy as np
from scipy.special import ndtr
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'cycle-456'))
from history import menu,contexts,base,I,D,h
def projection(V,C):
    return C@V.T@np.linalg.solve(V@C@V.T,V@C)
def scores(px,q,mu):
    sd=np.sqrt(np.maximum(px+q,1e-16))
    gain=np.sqrt(2/np.pi)*np.exp(-.5*(mu/sd)**2)/sd
    P=px*gain
    H=mu*(2*ndtr(mu/sd)-1)+(px+q)*gain
    return P,H
def run():
    d=np.random.default_rng(501).normal(size=(D,2));d[-1]*=2
    cov=d@d.T+.12*I
    triples=[ids for ids in combinations(range(len(menu)),3) if np.linalg.matrix_rank(menu[list(ids)])==3]
    V=menu[np.array(triples)];presence=np.array([[i in ids for ids in triples] for i in range(len(menu))])
    Cb=.8**2/D*I; mu=base[-1]*contexts[:,-1]
    Q=np.array([projection(v,Cb)[-1,-1] for v in V])[:,None]
    result=[]
    for family,C,seed in [('familiar',cov,4551),('rotated',np.roll(cov,2,(0,1)),4552)]:
        rng=np.random.default_rng(seed);pilot=rng.multivariate_normal(np.zeros(D),C,32)
        fitted=pilot.T@pilot/len(pilot)
        ph=np.array([projection(v,fitted) for v in V])
        px=np.einsum('ik,jkl,il->ji',contexts,ph,contexts)
        P,H=scores(px,Q,mu)
        col=np.arange(len(contexts));U=np.sqrt(2/np.pi)*np.sqrt(px)
        def protective(mask):
            peak=np.max(np.where(mask,H,-np.inf),axis=0)
            return np.where(mask&(H>=peak-1e-11),P,-np.inf).argmax(axis=0)
        pure=protective(np.ones_like(H,dtype=bool))
        replies=np.array([protective(mask[:,None]) for mask in presence])
        founder=P[replies,col].argmax(axis=0)
        strat=replies[founder,col]
        pairlist=list(combinations(range(len(menu)),2))
        replies2=np.array([protective((presence[i]&presence[j])[:,None]) for i,j in pairlist])
        pair=np.argmax(P[replies2,col],axis=0);strat2=replies2[pair,col]
        strat3=P.argmax(axis=0)
        priv=U.argmax(axis=0)
        actual=[]
        for label,ids in [('H',pure),('agenda',strat),('two',strat2),('three',strat3),('P',priv)]:
            Ptest=[];Htest=[];correctscience=[]
            for i,j in enumerate(ids):
                x=contexts[i];v=V[j]
                w=v.T@np.linalg.solve(v@fitted@v.T,v@fitted@x)
                # Correct conditional beta estimator; only fitted physical covariance may shift.
                cv=x@C@w;var=w@C@w
                q=Q[j,0] if label!='P' else 0.
                offset=mu[i] if label!='P' else 0.
                sd=np.sqrt(var+q);g=np.sqrt(2/np.pi)*np.exp(-.5*(offset/sd)**2)/sd
                Ptest.append(cv*g);Htest.append(mu[i]*(2*ndtr(offset/sd)-1)+(cv+q)*g)
                correctscience.append((x-w)@C@(x-w))
            actual.append(dict(policy=label,triples=np.array(triples)[ids].tolist(),private=float(np.mean(Ptest)),
                               commissioned=float(np.mean(Htest)),yield_mse=float(np.mean(correctscience))))
        fullpx=np.einsum('ik,kl,il->i',contexts,C,contexts)
        fp,fh=scores(fullpx,Cb[-1,-1],mu)
        result.append(dict(family=family,contexts=len(col),strict=int(sum(P[strat,col]>P[pure,col]+1e-9)),
                         fit_gain=float(np.mean(P[strat,col]-P[pure,col])),
                         fit_public_loss=float(np.mean(H[pure,col]-H[strat,col])),
                         first=founder.tolist(),locked_two=np.array(pairlist)[pair].tolist(),actual=actual,
                         control=[dict(slots=k,gain=float(np.mean(P[ids,col]-P[pure,col])),loss=float(np.mean(H[pure,col]-H[ids,col])),strict=int(sum(P[ids,col]>P[pure,col]+1e-9))) for k,ids in enumerate((pure,strat,strat2,strat3))],
                         unrestricted_sensors=dict(Hprivate=float(fp.mean()),Hpublic=float(fh.mean()),
                                                   Pprivate=float(np.mean(np.sqrt(2/np.pi*fullpx))))))
    (HERE/'results.json').write_text(json.dumps(result,indent=2))
    for r in result:
        print(r['family'],r['strict'],r['fit_gain'],r['fit_public_loss'])
        for v in r['actual']:print(v['policy'],v['private'],v['commissioned'],v['yield_mse'])
        print(r['unrestricted_sensors'])
if __name__=='__main__':run()
