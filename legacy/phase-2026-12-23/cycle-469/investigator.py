"""Train, serialize, and replay sequential measurement policies on real images."""
from functools import cache
from itertools import permutations
from pathlib import Path
import json
import numpy as np
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from standards import ROOT,H,P

PRICE=.008
def patches(images):
    return images.reshape(-1,4,2,4,2).sum(axis=(2,4)).reshape(-1,16)

def terminal(labels):
    # Rows are consequential acts: withhold, give one of two coarse labels, or an exact label.
    a=np.zeros((13,len(labels)),dtype=int)
    a[0]=1
    for p in (0,1):a[p+1]=2*(labels%2==p)
    for digit in range(10):a[3+digit]=3*(labels==digit)
    return a

class World:
    def __init__(self,x,y):
        self.x=x;self.y=y;self.nclass=int(y.max())+1
    @cache
    def counts(self,h):
        take=np.ones(len(self.y),bool)
        for j,v in h:take &= self.x[:,j]==v
        return np.bincount(self.y[take],minlength=self.nclass)

def append(h,j,v):
    return tuple(sorted((*h,(j,v))))

def planner(world,utility,grades=None):
    scores=utility[terminal(np.arange(10)) if grades is None else grades]
    @cache
    def dep(h,d,order):
        counts=world.counts(h);n=sum(counts)
        if not n:return 0.,('act',0)
        acts=scores@counts
        act=int(acts.argmax());best=acts[act];tree=('act',act)
        if d:
            sites=[order[0]] if order else [j for j in range(world.x.shape[1]) if all(i!=j for i,_ in h)]
            for j in sites:
                subs=[dep(append(h,j,v),d-1,order[1:] if order else ()) for v in (False,True)]
                value=subs[0][0]+subs[1][0]-PRICE*n
                if value>best+1e-9:
                    best=value;tree=('read',j,subs[0][1],subs[1][1])
        return best,tree
    return dep

def evaluate(tree,x,y):
    out=[];reads=[]
    for row in x:
        node=tree;k=0
        while node[0]=='read':
            k+=1;node=node[2+int(row[node[1]])]
        out.append(node[1]);reads.append(k)
    out=np.array(out);reads=np.array(reads)
    grade=terminal(y)[out,np.arange(len(y))]
    return out,dict(n=len(y),grade_counts=np.bincount(grade,minlength=4).tolist(),
                    H_net=float(np.mean(H[grade]-PRICE*reads)),
                    P_net=float(np.mean(P[grade]-PRICE*reads)),reads=float(reads.mean()))

def main():
    ds=load_digits()
    rest,test=train_test_split(np.arange(len(ds.target)),test_size=597,stratify=ds.target,random_state=469)
    early,later=train_test_split(rest,test_size=600,stratify=ds.target[rest],random_state=1469)
    data=patches(ds.images)
    thresholds=np.median(data[early],axis=0)
    x=data>thresholds
    world=World(x[rest],ds.target[rest]);first=World(x[early],ds.target[early])
    inherited=json.loads((ROOT/'inheritance.json').read_text())
    policies={}
    for name,u in [('faithful',H),('ordinal',np.array(inherited['ordinal'])),
                   ('elicited',np.array(inherited['calibrated'])),('private',P)]:
        solve=planner(world,u)
        policies[name]=solve((),3,())[1]
        if name=='faithful':
            policies['single']=solve((),1,())[1]
            # Fixed order known in advance; stopping based on outcomes is allowed.
            choices=(solve((),3,o) for o in permutations(range(16),3))
            policies['fixed']=max(choices,key=lambda v:v[0])[1]
        solve.cache_clear()
    policies['parent']=planner(first,H)((),1,())[1]
    # Private leaf replacement on exactly the faithful measurements and stop times.
    def private_leaf(tree,h):
        if tree[0]=='act':
            values=P[terminal(np.arange(10))]@world.counts(h)
            return ('act',int(values.argmax()))
        _,j,lo,hi=tree
        return ('read',j,private_leaf(lo,append(h,j,False)),private_leaf(hi,append(h,j,True)))
    policies['hybrid']=private_leaf(policies['faithful'],())
    packet=ROOT/'successor.json'
    packet.write_text(json.dumps(dict(thresholds=thresholds.tolist(),policies=policies)))
    child=json.loads(packet.read_text())
    testx=patches(ds.images[test])>child['thresholds']
    acts={};results={}
    for k,tr in child['policies'].items():
        acts[k],results[k]=evaluate(tr,testx,ds.target[test])
    for k in acts:results[k]['action_changes_from_H']=int(np.sum(acts[k]!=acts['faithful']))
    (ROOT/'results.json').write_text(json.dumps(results,indent=2))
    print(json.dumps(results,indent=1))
if __name__=='__main__':main()
