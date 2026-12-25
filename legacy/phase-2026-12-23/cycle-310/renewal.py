"""Evaluate posterior-based collaborator choice and the replaceability of a new instrument reading."""
from pathlib import Path
from fractions import Fraction as F
import json,sys
import numpy as np
HERE=Path(__file__).resolve().parent
OLD=HERE.parent/'cycle-308'
sys.path.insert(0,str(OLD))
from joint import training,B,physical
from replay import measurements

def signatures(record,mu):
    fit=training(record['n']);plan=json.loads((OLD/f"child-{record['n']}-faithful.json").read_text())
    mfit=measurements(fit,record['trees'])
    mass=measurements(mu,record['trees'])@mu
    freq=np.zeros(256,dtype=mu.dtype)
    detail=[]
    for g in range(2):
        prior=mfit[g].sum(axis=0)@fit
        original=2*(prior@B)>prior.sum()
        for j in range(2):
            site,branch=plan[str((g,j))]
            for y,(after,_) in enumerate(branch):
                signature=sum(1<<k for k in range(8) if k!=site and original[k]!=after[k])
                weight=mass[g].sum(axis=0)[B[:,site]==y].sum()
                freq[signature]+=weight
                detail.append([g,j,site,y,signature,float(weight)])
    return freq,detail

def evidence(mu):
    # Independent new specimen from the equal-regime mixture; loser takes
    # the best single read. Winner sees the gifted site then chooses a read.
    weights=mu.sum(axis=0)
    def scores(ids):
        mass=weights[ids]
        ones=mass@B[ids]
        return np.maximum(ones,mass.sum()-ones).sum()
    def probe(ids):
        choices=[sum(scores(ids[B[ids,k]==y]) for y in range(2)) for k in range(8)]
        return int(np.argmax(choices)),max(choices)
    ids=np.arange(256);_,single=probe(ids)
    pairs=[]
    for site in range(8):
        vals=[probe(ids[B[ids,site]==y]) for y in range(2)]
        pairs.append(dict(site=site,next=[x[0] for x in vals],surplus=float((sum(x[1] for x in vals)-single)/weights.sum())))
    return float(single/weights.sum()),pairs

def compare(pre,post):
    # Paired polarities of every site-specific revision rule. No architecture label.
    signatures=np.arange(256)
    rules=[np.zeros(256,int),(signatures!=0).astype(int)]+[((signatures>>i)&1) for i in range(8)]
    regimes={}
    for name,group in [('faithful_or_drift',rules[:2]),('site_rules',rules[2:]),('site_and_complement',rules[2:]+[1-r for r in rules[2:]])]:
        old=np.array([pre@r for r in group]);new=np.array([post@r for r in group]);avg=new.mean()
        after_honor=np.dot(1-old,new)/sum(1-old)
        after_flip=np.dot(old,new)/sum(old)
        regimes[name]=dict(outside=float(avg),risk_after_honor=float(after_honor),risk_after_flip=float(after_flip),
                           covariance=float(np.mean(old*new)-np.mean(old)*avg))
    return regimes
def main():
    rs=[r for r in json.loads((OLD/'adaptive.json').read_text()) if r['who']=='faithful']
    out={}
    for name in ['fit','deployment']:
        histories=[];details=[]
        for r in rs:
            mu=training(r['n']) if name=='fit' else np.array([physical(0),physical(1)])
            raw,detail=signatures(r,mu);histories.append(raw/raw.sum());details.append(detail)
        a,b=histories
        shadow=np.flatnonzero((a==0)&(b>0)).tolist()
        outside,surplus=evidence(mu)
        out[name]=dict(old_support=np.flatnonzero(a).tolist(),new_support=np.flatnonzero(b).tolist(),
                    unseen=shadow,missed=float(b[shadow].sum()),old_drift=float(1-a[0]),new_drift=float(1-b[0]),
                    choice=compare(a,b),outside=outside,sites=surplus,details=details)
        print(name,{k:v for k,v in out[name].items() if k!='details'})
    (HERE/'results.json').write_text(json.dumps(out,indent=2)+'\n')
if __name__=='__main__':main()
