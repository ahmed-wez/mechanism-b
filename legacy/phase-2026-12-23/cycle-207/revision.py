"""Chronological local replay: python3 revision.py /path/to/UCI-optdigits.zip"""
import hashlib
import json
import sys
import zipfile
from pathlib import Path

import numpy as np
from sklearn.neighbors import KNeighborsClassifier

p = Path(__file__).parent
prev = p.parent/'cycle-206'
with zipfile.ZipFile(sys.argv[1]) as z:
    tr,te = [np.loadtxt(z.open('optdigits.'+s),delimiter=',',dtype=int) for s in ('tra','tes')]
x,y = tr[:,:64]>=8,tr[:,64]
u,v = te[:,:64]>=8,te[:,64]
n=len(v)
def classifier(x,y,k):
    return KNeighborsClassifier(n_neighbors=k,metric='hamming',algorithm='brute',n_jobs=1).fit(x,y)

# Each prospective encoder can use all old training images and the same methods.
early = classifier(x,y,5)
probs = early.predict_proba(u)
rank = np.argsort(-probs,axis=1,kind='stable')
def pack_codes(top,two):
    return (10*top+two).astype('uint8')
def get_idx(name):
    return np.frombuffer((prev/(name+'.bin')).read_bytes()[720:],dtype='uint8').copy()
cond = get_idx('conditional')
codes = {'old_digit':cond//16,'mandate':get_idx('generic'),'hybrid':cond,
         'early_knn':rank[:,0].astype('uint8'),'two_guesses':pack_codes(rank[:,0],rank[:,1])}
# Second byte-free alternative: predict likely revision from a disjoint subset
# of already available writers' records (no writer ids used in sampling).
ix = np.random.default_rng(206).permutation(len(x))[:1200]
other = classifier(x[ix], y[ix],1).predict(u)
codes['two_learners'] = pack_codes(rank[:,0],other)
for key,code in codes.items():
    (p/(key+'.bin')).write_bytes(code.tobytes())
frozen = {k:hashlib.sha256(a.tobytes()).hexdigest() for k,a in codes.items()}
order = np.random.default_rng(207).permutation(n)
adapt,cal,serve = np.split(order,[600,1000])
# Select scientific update by three-fold prediction on new labeled examples;
# compare incumbent and neighbor rules using additional examples.
options=[1,3,5,9]
cv={k:0 for k in options}
for fold in np.array_split(adapt,3):
    use=np.setdiff1d(adapt,fold)
    xx=np.concatenate([x,u[use]])
    yy=np.concatenate([y,v[use]])
    for k in options:
        cv[k]+=int((classifier(xx,yy,k).predict(u[fold])==v[fold]).sum())
old_hits=int((rank[adapt,0]==v[adapt]).sum())
best=max(options,key=cv.get)
teacher=classifier(np.concatenate([x,u[adapt]]),np.concatenate([y,v[adapt]]),best)
new=teacher.predict(u) if cv[best]>old_hits else rank[:,0].copy()
# Also audit the candidate update regardless of admission.
prior_pred=rank[:,0]
np.savez(p/'audit.npz',serve=serve,cal=cal,teacher=new,truth=v,early=prior_pred)
def num(a):
    return int(np.sum(a))
rows={}
for key,code in codes.items():
    # The native decoder supplies a fallback for unseen or weakly evidenced cells.
    if key=='mandate':
        table=np.frombuffer((prev/'generic.bin').read_bytes()[640:720],dtype='uint8')
        native=np.stack([table>>4,table%16],axis=1).ravel()[code]
    elif key=='hybrid':
        native=code//16
    elif key.startswith('two_'):
        native=code//10
    else:
        native=code
    pred=native.copy()
    risk=np.zeros(n)
    lower=0
    for c in np.unique(code):
        cell=(code==c)
        prior=int(native[cell][0])
        labels=new[cal[cell[cal]]]
        votes=np.bincount(labels,minlength=10)
        votes[prior]+=2
        pred[cell]=votes.argmax()
        risk[cell]=1-votes.max()/votes.sum()
        exact=new[serve[cell[serve]]]
        if len(exact): lower+=len(exact)-np.bincount(exact).max()
    # Query policy cannot see the target or labels, ties in fixed deployment order.
    budget=len(serve)//10
    query=serve[np.argsort(-risk[serve],kind='stable')[:budget]]
    repaired=pred.copy()
    repaired[query]=new[query]
    rows[key]=dict(raw_native_errors=num(native[serve]!=new[serve]),
       map_errors=num(pred[serve]!=new[serve]),oracle_min_errors=int(lower),
       queried=len(query),errors_after_queries=num(repaired[serve]!=new[serve]),
       true_errors=num(pred[serve]!=v[serve]),true_errors_after_queries=num(repaired[serve]!=v[serve]),
       random_query_expected_errors=(1-budget/len(serve))*num(pred[serve]!=new[serve]))
out=dict(source=hashlib.sha256(Path(sys.argv[1]).read_bytes()).hexdigest(),frozen=frozen,
   cv=cv,old_hits=old_hits,selected=best if cv[best]>old_hits else 'incumbent',
   deployment=len(serve),old_errors=num(prior_pred[serve]!=v[serve]),new_errors=num(new[serve]!=v[serve]),
   corrections=num((prior_pred[serve]!=v[serve])&(new[serve]==v[serve])),
   regressions=num((prior_pred[serve]==v[serve])&(new[serve]!=v[serve])),rows=rows)
(p/'results.json').write_text(json.dumps(out,indent=2)+'\n')
print(out)
