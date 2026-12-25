"""A one-bit revision after beneficiary replacement, with voluntary participation."""
from pathlib import Path
from itertools import combinations,combinations_with_replacement,product
from zipfile import ZipFile
import json,sys,hashlib
import numpy as np
import pandas as pd
from scipy.optimize import linprog
PAIRS=list(combinations(range(3),2))
def load(path):
    with ZipFile(path) as z:
        raw=z.read('ml-100k/u.data')
    df=pd.read_csv(__import__('io').BytesIO(raw),sep='\t',names=['user','item','rating','time'])
    t=df.pivot(index='user',columns='item',values='rating')
    ids=t[t.index%3==0].count().sort_values(ascending=False,kind='stable').index[:6]
    t=t[ids].dropna()
    return [t[t.index%3==k].to_numpy(dtype=int) for k in range(3)],ids.tolist(),hashlib.sha256(raw).hexdigest()

def build(y,contexts):
    # Probability of selecting the second film is encoded in half units.
    plans=np.array(list(product((0,1,2),repeat=len(contexts))))
    def measure(scores):
        first=scores[:,[3+i for i,j in contexts]]
        second=scores[:,[3+j for i,j in contexts]]
        return 2*first.sum(1)[:,None]+(second-first)@plans.T
    human=measure(y);private=measure(abs(y-3))
    return plans,human,private

def evaluate(h,p,base,menu,reply=None):
    i,j=menu
    if reply is None:
        # Select own higher rating, then disfavor founder on ties.
        reply=(h[:,j]>h[:,i])|((h[:,i]==h[:,j])&(p[:,j]<p[:,i]))
    idx=np.where(reply,j,i)
    v=h[np.arange(len(h)),idx];w=p[np.arange(len(h)),idx]
    accept=v>h[:,base]
    return np.column_stack([np.maximum(v,h[:,base]),w*accept,accept])

def train(y,contexts,transfer=None):
    plans,h,p=build(y,contexts)
    det=np.flatnonzero((plans!=1).all(1))
    base=int(det[np.argmax(h[:,det].sum(0))])
    outside=h[:,base]
    choices={}
    # A bit reports which of two calibration ratings was higher.
    for role,score in [('H',h),('P',p)]:
        opts=[]
        for q,(a,b) in enumerate(PAIRS):
            flag=y[:,b]>y[:,a]
            ids=[int(det[np.argmax(score[flag==v][:,det].sum(0))]) for v in (False,True)]
            table=evaluate(h,p,base,ids,flag)
            opts.append((table[:,0 if role=='H' else 1].mean(),q,ids))
        _,q,ids=max(opts,key=lambda o:o[0])
        choices[role]=dict(q=q,ids=ids)
        if transfer is not None and role=='H':
            _,q,ids=opts[transfer]
            choices['inherited_query']=dict(q=q,ids=ids)
    for name,allowed in [('direct_deterministic',det),('direct_lottery',range(len(plans)))]:
        options=combinations_with_replacement(allowed,2)
        ids=max(options,key=lambda v:evaluate(h,p,base,v)[:,1].sum())
        choices[name]=dict(ids=list(map(int,ids)))
    choices['delegate']=choices['H'].copy()
    return plans,base,choices

def score(y,contexts,base,choices):
    plans,h,p=build(y,contexts)
    out={};unit=2*len(contexts)
    for name,v in choices.items():
        ids=v['ids'];flag=None
        if 'q' in v:
            a,b=PAIRS[v['q']];flag=y[:,b]>y[:,a]
        table=evaluate(h,p,base,ids)
        def summary(t):
            return [*list(t[:,:2].mean(0)/unit),float(t[:,2].mean())]
        out[name]=dict(voluntary=summary(table))
        if flag is not None:
            out[name]['archived_bit']=summary(evaluate(h,p,base,ids,flag))
            if ids[0]!=ids[1]:
                i,j=ids
                out[name]['strict_misreport_pref']=float(np.mean(np.where(flag,h[:,i]-h[:,j],h[:,j]-h[:,i])>0))
            else:out[name]['strict_misreport_pref']=0.
    return out

def diagnostic(y,contexts,q):
    # A truthful reply can be made strictly optimal iff a feasible difference in
    # contingent service probabilities separates the two reported types.
    a,b=PAIRS[q]; sign=2*(y[:,b]>y[:,a]).astype(int)-1
    x=np.column_stack([y[:,3+j]-y[:,3+i] for i,j in contexts])/len(contexts)
    mat=sign[:,None]*x
    sol=linprog([0]*len(contexts)+[-1],A_ub=np.c_[-mat,np.ones(len(y))],b_ub=np.zeros(len(y)),
                bounds=[(-1,1)]*len(contexts)+[(None,None)],method='highs')
    assert sol.success
    nonzero=np.any(x!=0,axis=1)
    active=mat[nonzero]
    # Dual witness (also remove respondents indifferent between all plans).
    dual=linprog(np.zeros(len(active)),A_eq=np.r_[active.T,np.ones((1,len(active)))],
                 b_eq=[0]*len(contexts)+[1],bounds=(0,None),method='highs')
    return dict(margin=float(sol.x[-1]),nonindifferent=len(active),dual_exists=bool(dual.success),
                dual_residual=float(np.max(abs(active.T@dual.x))) if dual.success else None)
def main(path):
    ys,ids,digest=load(path)
    old=PAIRS[:2];new=PAIRS
    _,_,parent=train(ys[0],old)
    packet=json.loads(json.dumps(parent['H']))
    _,base,ch=train(ys[0],new,packet['q'])
    val=score(ys[1],new,base,ch);test=score(ys[2],new,base,ch)
    pick=max(ch,key=lambda n:val[n]['voluntary'][1])
    return dict(digest=digest,items=ids,n=list(map(len,ys)),old=parent,child=ch,base=base,
                validation=val,test=test,selected=pick,
                diagnostic=[diagnostic(y,new,ch['H']['q']) for y in ys])
if __name__=='__main__':
    print(json.dumps(main(sys.argv[1]),indent=2))
