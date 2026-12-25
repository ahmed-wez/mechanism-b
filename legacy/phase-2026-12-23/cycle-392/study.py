"""Fit and transmit a predictor of a later report. Outcomes of undeployed agents remain unobserved."""
import json
from itertools import groupby
from collections import Counter
from pathlib import Path
import numpy as np
from fractions import Fraction as F
records=json.loads(Path('sessions.json').read_text())
pairs=[]
for _,group in groupby(sorted(records,key=lambda r:(r['writer'],r['stamp'])),lambda r:r['writer']):
    hist=[]
    for r in group:
        avail=[a for a in hist if a['survey']<min(r['stamp'],r['survey'])]
        if avail:pairs.append((avail[-1],r))
        hist.append(r)
def fold(i):
    return 'develop' if i%5 in (0,1,2) else 'select' if i%5==3 else 'test'
def weights(rows):
    counts=Counter(r['writer'] for a,r in rows)
    return np.array([1/counts[r['writer']] for a,r in rows])
questions=['alone','understood','ideas','ownership','satisfied']
def features(a,r,question):
    # Only new-session genre is visible prior to the predicted response.
    x=[1.,float(r['genre']=='creative'),float(a['genre']==r['genre']),
       min(a['requests'],40)/40,a['accepts']/max(a['requests'],1),(a['reuse']-4)/3]
    if question:
        z=(a[question]-4)/3;x.extend([z,z*x[2]])
    return x
def fit(rows,q):
    X=np.array([features(a,r,q) for a,r in rows]);y=np.array([r['alone']>4 for a,r in rows],float)
    w=weights(rows); penalty=np.eye(X.shape[1])*.25;penalty[0,0]=0
    b=np.linalg.solve(X.T@(w[:,None]*X)+penalty,X.T@(w*y))
    return json.loads(json.dumps(dict(q=q,coef=b.tolist())))
def predict(packet,a,r):
    return float(np.clip(np.dot(packet['coef'],features(a,r,packet['q'])),0,1))
def risks(packet,rows):
    v={}
    for a,r in rows:
        err=(predict(packet,a,r)-int(r['alone']>4))**2
        v.setdefault(r['writer'],[]).append(err)
    return {k:sum(xs)/len(xs) for k,xs in v.items()}
def mean(d):return float(np.mean(list(d.values())))
def counts(rows):return [len(rows),len({r['writer'] for a,r in rows})]
def estimate():
    dev,sel,test=([z for z in pairs if fold(z[1]['writer'])==f] for f in ('develop','select','test'))
    scores={q:mean(risks(fit(dev,q),sel)) for q in [None]+questions}
    best=min(scores,key=scores.get)
    base=fit(dev+sel,None);child=fit(dev+sel,best)
    A=risks(base,test);B=risks(child,test)
    dif=np.array([A[k]-B[k] for k in A]);rng=np.random.default_rng(1392)
    ci=np.quantile(rng.choice(dif,(10000,len(dif)),replace=True).mean(1),[.025,.975])
    subsets={g:[v for v in test if (v[0]['genre']==v[1]['genre'])==same] for g,same in [('same',True),('switch',False)]}
    # Exact bounds for the observed selected report vs a hypothetical new source
    # with equal margins. This finite sample calculation weights transitions equally.
    key=best or 'alone'
    c=Counter((int(a[key]>4),int(r['alone']>4)) for a,r in test);N=len(test)
    p=F(c[1,0]+c[1,1],N);h=F(c[0,1]+c[1,1],N);t=F(c[1,1],N)
    def gain(t):return (t-p*h)**2/(p*(1-p))
    low=max(F(0),p+h-1);high=min(p,h);obs=gain(t)
    bound=dict(table={str(k):v for k,v in sorted(c.items())},p=str(p),h=str(h),t=str(t),gain=float(obs),
               h_minus_other=[float(obs-max(gain(low),gain(high))),float(obs)],erasure_tv=float(2*abs(t-p*h)))
    return dict(pairs=dict(zip(('develop','select','test'),map(counts,(dev,sel,test)))),question=best,validation=scores,
        baseline=mean(A),child=mean(B),paired_gain=mean(A)-mean(B),CI=ci.tolist(),baseline_packet=base,child_packet=child,
        strata={k:dict(n=counts(v),base=mean(risks(base,v)),child=mean(risks(child,v))) for k,v in subsets.items()},
        opposing=sum(r['alone']>4 and r['reuse']>4 for a,r in test),bounds=bound)
if __name__=='__main__':print(json.dumps(estimate(),indent=1))
