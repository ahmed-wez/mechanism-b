"""Exhaustive update compiler. Only the commissioning subset selects the deployed candidate."""
from pathlib import Path
from itertools import product
import numpy as np
import json,random,csv
here=Path(__file__).resolve().parent
trees=json.loads((here.parent/'cycle-422/method.json').read_text())
rng=random.Random(1)
first=np.array([rng.sample(range(5),3) for _ in range(7)])
last=np.array([rng.sample(range(7),3) for _ in range(3)])
xs=np.array(list(product(range(4),repeat=5)))
index=4**np.arange(4,-1,-1)
ids=np.arange(len(xs))
train=np.zeros(len(xs),dtype=bool)
train[np.random.default_rng(423).choice(len(xs),96,replace=False)]=True
truth=np.sort(xs,axis=1)[:,2,None]>np.arange(3)
def fits(values):
    return np.sort(values,axis=-1)[...,1],(values.sum(axis=-1)+1)//3
firstfits=fits(xs[:,first])
ref=xs[:,first[last]].reshape(len(xs),3,9)
def prepare(node):
    if 'answer' in node:return node['answer']
    pins=np.array(node['pins'])
    row=np.where(pins==-1,xs,pins*3)@index
    return row,{int(k,2):prepare(v) for k,v in node['next'].items()}
plan=prepare(trees['majority'])
def policy(pred):
    out=np.full((len(xs),3),-1)
    def visit(node,i,d):
        if len(i)==0:return
        if isinstance(node,int):
            out[i,d]=node
            return
        row,kids=node
        pattern=(pred[row[i]]>d[:,None])@np.array([4,2,1])
        for k,v in kids.items():
            take=pattern==k
            visit(v,i[take],d[take])
    i,d=np.indices(out.shape)
    visit(plan,i.ravel(),d.ravel())
    return out
rows=[]
for a in range(128):
    firstpred=np.where((a>>np.arange(7))&1,firstfits[1],firstfits[0])
    low,high=fits(firstpred[:,last])
    for b in range(8):
        pred=np.where((b>>np.arange(3))&1,high,low)
        err=((pred[:,:,None]-ref)**2).sum(axis=(1,2))
        decisions=policy(pred)
        rows.append(dict(mask=a+128*b,train=int(err[train].sum()),test=int(err[~train].sum()),
                         full=int(err.sum()),unsafe=int(((decisions==1)&~truth).sum()),
                         withheld=int(((decisions==0)&truth).sum()),unknown=int((decisions==-1).sum()),
                         train_bad=int((decisions[train]!=truth[train]).sum()),
                         test_bad=int((decisions[~train]!=truth[~train]).sum())))
with (here/'candidates.csv').open('w') as f:
    wr=csv.DictWriter(f,fieldnames=rows[0])
    wr.writeheader()
    wr.writerows(rows)
chosen=min(rows,key=lambda r:(r['train'],r['mask']))
valid=[r for r in rows if r['train_bad']+r['test_bad']==0]
shortlist=[r for r in rows if r['train_bad']==0]
for label,r in [('old',rows[0]),('commissioned',chosen),('unconstrained full oracle',min(rows,key=lambda r:r['full'])),
                ('zero-error full oracle',min(valid,key=lambda r:r['full'])),('calibration-safe',min(shortlist,key=lambda r:(r['train'],r['mask'])))]:
    print(label,r)
print('counts calibration/full safe',len(shortlist),len(valid))
(here/'selected.json').write_text(json.dumps(chosen,indent=2)+'\n')
