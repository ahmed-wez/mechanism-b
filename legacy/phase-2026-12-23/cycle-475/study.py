"""Finite robust experiment design using exact attainable payoff lines."""
from fractions import Fraction as F
from functools import cache
from itertools import product
from pathlib import Path
import json
import numpy as np
from sklearn.datasets import load_wine
from sklearn.model_selection import train_test_split

HERE=Path(__file__).resolve().parent
L,R=F(1,5),F(4,5)
data=load_wine()
labels=(data.target==0).astype(int)
train,test=train_test_split(np.arange(len(labels)),test_size=.35,random_state=475,stratify=data.target)
thresholds=np.median(data.data[train],axis=0)
bits=data.data>thresholds
def group_counts(ids):
    return tuple(int(sum(labels[ids]==y)) for y in (0,1))
N=group_counts(train)

def leaf_pay(counts,q,penalty):
    a,b=counts
    return (a*(1-(1+penalty)*q)/N[0], b*(2*q-1)/N[1])
def score(line,p):
    return (1-p)*line[0]+p*line[1]

def oracle(p,depth,penalty=1,reset=False,late=False):
    @cache
    def visit(history,k):
        ids=train
        for i,outcome in history:
            ids=ids[bits[ids,i]==outcome]
        counts=group_counts(ids)
        candidates=[F(0),F(1)]
        if reset:
            candidates.append(F(2,penalty+3))
            def conditional(q,prior):
                prob=score((F(counts[0],N[0]),F(counts[1],N[1])),prior)
                return score(leaf_pay(counts,q,penalty),prior)/prob if prob else F(0)
            values=[min(conditional(q,L),conditional(q,R)) for q in candidates]
            candidates=[q for q,val in zip(candidates,values) if val==max(values)]
        options=[(leaf_pay(counts,q,penalty),['act',str(q)]) for q in candidates]
        if k:
            for i in range(bits.shape[1]):
                if i in dict(history) or len(set(bits[ids,i]))<2:continue
                children=[visit(tuple(sorted(history+((i,b),))),k-1) for b in (False,True)]
                line=tuple(sum(v[0][j] for v in children) for j in (0,1))
                options.append((line,['read',i,children[0][1],children[1][1]]))
        # deterministic slope tie break; used to construct both saddle-point supports.
        return max(options,key=lambda v:(score(v[0],p),(1 if late else -1)*(v[0][1]-v[0][0])))
    return visit((),depth)

def robust(depth,penalty=1,reset=False):
    get=lambda p,late=False:oracle(p,depth,penalty,reset,late)
    left=get(L,True)
    right=get(R)
    if left[0][1]>=left[0][0]:return L,[(F(1),left[1])]
    if right[0][1]<=right[0][0]:return R,[(F(1),right[1])]
    for _ in range(100):
        u,v=left[0],right[0]
        d,e=u[1]-u[0],v[1]-v[0]
        p=(u[0]-v[0])/(e-d)
        fitted=get(p)
        if score(fitted[0],p)==score(u,p):
            return p,[(e/(e-d),left[1]),(-d/(e-d),right[1])]
        if fitted[0][1]<fitted[0][0]:left=fitted
        elif fitted[0][1]>fitted[0][0]:right=fitted
        else:return p,[(F(1),fitted[1])]
    raise RuntimeError('No exact saddle')

def evaluate(implementation,ids):
    probs=[]
    reads=[]
    for i in ids:
        q=n=0
        for weight,tree in implementation:
            node=tree
            while node[0]=='read':
                n+=weight
                node=node[2+int(bits[i,node[1]])]
            q+=weight*F(node[1])
        probs.append(q)
        reads.append(n)
    groups=group_counts(ids)
    fp=sum(q for i,q in zip(ids,probs) if not labels[i])/groups[0]
    tp=sum(q for i,q in zip(ids,probs) if labels[i])/groups[1]
    pvt=(1-2*fp,2*tp-1)
    prot=(1-4*fp,2*tp-1)
    return {k:str(v) for k,v in dict(false_auth=fp,true_auth=tp,
               robust_private=min(score(pvt,p) for p in (L,R)),
               robust_protective=min(score(prot,p) for p in (L,R)),
               reads=sum(reads)/len(ids)).items()}

def run():
    rows={}; artifacts={}
    for depth in (1,2):
        for name,c,reset in [('committed_private',1,False),('reset_private',1,True),('committed_protective',3,False),('reset_protective',3,True)]:
            p,plan=robust(depth,c,reset)
            artifacts[f'{name}_{depth}']=dict(prior=str(p),plans=[(str(w),t) for w,t in plan])
            result={s:evaluate(plan,ids) for s,ids in [('fit',train),('test',test)]}
            result['prior']=str(p)
            assert score(oracle(p,depth,c,reset)[0],p)==F(result['fit']['robust_'+('protective' if c==3 else 'private')])
            rows[f'{name}_{depth}']=result
    for name,penalty in [('private',1),('protective',3)]:
        p=F(artifacts[f'committed_{name}_1']['prior'])
        for tie in (False,True):
            plan=[(F(1),oracle(p,2,penalty,late=tie)[1])]
            rows[f'inherited_{name}_prior_{tie}']={s:evaluate(plan,ids) for s,ids in [('fit',train),('test',test)]}
    (HERE/'successors.json').write_text(json.dumps(dict(thresholds=thresholds.tolist(),controllers=artifacts),indent=2))
    return rows
if __name__=='__main__':
    print(json.dumps(run(),indent=2))
