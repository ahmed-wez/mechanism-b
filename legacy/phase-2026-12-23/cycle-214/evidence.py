"""python3 evidence.py /path/to/UCI-dry-bean.zip"""
import hashlib,io,itertools,json,math,sys,zipfile
from collections import Counter
from fractions import Fraction
from pathlib import Path
import numpy as np
from scipy.io import arff
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split

p=Path(__file__).parent
src=Path(sys.argv[1])
with zipfile.ZipFile(src) as z:
    d,_=arff.loadarff(io.StringIO(z.read(next(x for x in z.namelist() if x.endswith('.arff'))).decode()))
names=list(d.dtype.names[:-1])
x=np.column_stack([d[n] for n in names])
labels=d['Class'].astype(str)
_,idx=np.unique(x,axis=0,return_index=True)
x=x[idx];labels=labels[idx]
area=x[:,0].astype(int)
train,test=train_test_split(np.arange(len(x)),stratify=labels,random_state=214,test_size=.4)
# Discover scalar laws on three varieties; reserve all others for transfer.
varieties=sorted(set(labels))
fit=train[np.isin(labels[train],varieties[:3])]
foreign=test[~np.isin(labels[test],varieties[:3])]
# The smallest-numerator rational with bounded denominator is unique here
# under the stated precision. Estimate support then validate divisibility.
cap=2**19
def nums(vals):
    return np.fromiter((Fraction(float(v)).limit_denominator(cap).numerator for v in vals),dtype=np.int64)
single={}
candidates={}
for i,n in enumerate(names[1:],1):
    if x[fit,i].max()>=1 or x[fit,i].min()<=.01:continue
    numer=nums(x[:,i])
    rate=float(np.mean(area[fit]%numer[fit]==0))
    single[n]=rate
    if rate==1:candidates[n]=numer
assert set(candidates)=={'Extent','Solidity'}
unit=np.lcm.reduce(list(candidates.values()))
single_fidelity={n:float(np.mean(v[foreign]==area[foreign])) for n,v in candidates.items()}
learned_ratio={n:'reduced numerator divides area' for n in candidates}
packet=dict(cap=cap,fields=list(candidates),operation='lcm of reduced numerators',screen=single)
(p/'method.json').write_text(json.dumps(packet,indent=2)+'\n')
packet=json.loads((p/'method.json').read_text())
def inherit(rows):
    return np.lcm.reduce([nums(x[rows,names.index(n)]) for n in packet['fields']])
assert np.array_equal(unit[foreign],inherit(foreign))
# Match ordinary data-driven reconstruction with a protocol that knows exact
# multiples, plus exact area on request. Binary private decision only.
features=x[:,[names.index(n) for n in packet['fields']]]
cut=int(np.median(area[train]))
goal=area>cut
guaranteed=(unit>cut)|((cap//unit)*unit<=cut)
metrics={}
for tag,f in [('raw_ratios',features),('rounded_3',features.round(3)),
              ('decoded',np.column_stack([features,unit]))]:
    m=RandomForestClassifier(n_estimators=80,min_samples_leaf=3,random_state=214,n_jobs=1)
    m.fit(f[train],goal[train])
    pred=m.predict(f[test])
    v=dict(size_accuracy=float(np.mean(pred==goal[test])),size_errors=int(np.sum(pred!=goal[test])))
    uncertainty=1-m.predict_proba(f[test]).max(axis=1)
    if tag=='decoded':
        uncertainty[guaranteed[test]]=-1
        pred[guaranteed[test]]=unit[test][guaranteed[test]]>cut
        v['size_errors_with_certificate']=int(np.sum(pred!=goal[test]))
    budgets={}
    for n in (100,500,1000):
        query=np.argsort(-uncertainty,kind='stable')[:n]
        left=pred.copy()
        left[query]=goal[test][query]
        budgets[n]=dict(remaining_errors=int(np.sum(left!=goal[test])),
            random_expected_errors=float(np.sum(pred!=goal[test])*(1-n/len(test))))
    v['review']=budgets
    m.fit(f[train],labels[train])
    v['variety_accuracy']=float(np.mean(m.predict(f[test])==labels[test]))
    metrics[tag]=v
pred=unit[test]>cut
# Ask only for the binary decision, and only when more than one answer is feasible.
ask=~guaranteed[test]
repaired=np.where(ask,goal[test],pred)
assert np.all(repaired==goal[test])
out=dict(source=hashlib.sha256(src.read_bytes()).hexdigest(),rows=len(d),unique=len(x),fit=len(fit),test=len(test),train=len(train),
    foreign=len(foreign),fit_varieties=varieties[:3],ratio_candidates=single,single_fidelity=single_fidelity,
    foreign_factor_counts=dict(Counter(map(int,area[foreign]//unit[foreign]))),foreign_divisible=int(sum(area[foreign]%unit[foreign]==0)),
    test_min_exact=int(sum(unit[test]==area[test])),cap=cap,area_max=int(area.max()),cut=cut,
    min_errors=int(np.sum(pred!=goal[test])),queries=int(ask.sum()),metrics=metrics)
(p/'results.json').write_text(json.dumps(out,indent=2)+'\n')
print(out)
