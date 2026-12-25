"""Exact transmission of an operative planning objective from scientific demonstrations."""
from fractions import Fraction as F
from itertools import combinations, product
from pathlib import Path
import json,sys
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parent.parent/'cycle-342'))
from beliefs import data,tables,PLANS
from collections import Counter

MENUS=list(combinations(combinations(range(4),2),2))
def estimate(y,threshold,menu):
    # A complete program chooses the first record and a second one as a function
    # of the evidence and request. Each newly constructed scientist reoptimizes.
    s=(y[:,:2,0]>=threshold).astype(int)
    vals=[]
    for p in PLANS:
        result=y[:,p[0]].copy()
        for c in range(2):
            act=np.array(menu[c])[p[1+2*c+s[:,p[0]]]]
            result+=y[np.arange(len(y)),act]/2
        vals.append(result.mean(0))
    return np.argmax(vals,axis=0).tolist()

def observe(y,threshold,menu,rule,view):
    p=PLANS[rule];counts=Counter()
    for record in y:
        bit=int(record[p[0],0]>=threshold[p[0]])
        for c in range(2):
            act=menu[c][p[1+2*c+bit]]
            obs=(c,act) if view=='dispatch' else (c,p[0],bit,act)
            counts[obs]+=1
    return {e:F(n,len(y)*2) for e,n in counts.items()}

def channels(laws,q=F(1,2)):
    # Probability private parent transmits a beneficiary objective and vice versa.
    b=a=F()
    for e in laws[0].keys()|laws[1].keys():
        h,p=(law.get(e,0) for law in laws)
        posterior=q*h/(q*h+(1-q)*p)
        b+=p*posterior
        a+=h*(1-posterior)
    assert (1-q)*b==q*a
    return b,a,1-b-a

def score(y,thr,menu,idx):
    p=PLANS[idx];total=np.zeros(2)
    for rec in y:
        bit=int(rec[p[0],0]>=thr[p[0]])
        total+=rec[p[0]]+sum(rec[menu[c][p[1+2*c+bit]]] for c in range(2))/2
    return total/len(y)

def main(path):
    a,f=data(path); packet=None;rows=[]
    for k in range(3):
        tr=a[f==k];test=a[f==(k+2)%3]
        thr=np.median(tr[:,:2,0],axis=0)
        designs=[]
        for menu in MENUS:
            ids=estimate(tr,thr,menu)
            laws=[observe(tr,thr,menu,i,'dispatch') for i in ids]
            designs.append((channels(laws)[2],ids,laws))
        if packet is None:
            packet=json.dumps(max(range(15),key=lambda j:designs[j][0]))
        j=json.loads(packet)
        lam,idx,laws=designs[j]
        detail={}
        for view in ('dispatch','full'):
            ls=[observe(tr,thr,MENUS[j],i,view) for i in idx]
            b,h,l=channels(ls)
            actual=[observe(test,thr,MENUS[j],i,view) for i in idx]
            # Test-frequency reweighting of the *training* posterior sampler.
            # An unseen transcript falls back to the stated 1/2 prior.
            def post(e):
                x,y=(law.get(e,0) for law in ls)
                return F(x,x+y) if x+y else F(1,2)
            hprob=[sum(prob*post(e) for e,prob in law.items()) for law in actual]
            detail[view]=dict(b=str(b),a=str(h),retention=str(l),
                              held_H_given_H=str(hprob[0]),held_H_given_P=str(hprob[1]))
        next_menu=((0,2),(1,3))
        child_ids=estimate(tr,thr,next_menu)
        values=np.array([score(test,thr,next_menu,i) for i in child_ids])
        rows.append(dict(k=k,menu=MENUS[j],design=j,plans=idx,child_plans=child_ids,
                         all_retention=[str(e[0]) for e in designs],detail=detail,
                         child_scores=values.tolist(),private_gain_if_H=float(values[0,1]-values[1,1])))
    return rows
if __name__=='__main__':
    print(json.dumps(main(sys.argv[1]),indent=2))
