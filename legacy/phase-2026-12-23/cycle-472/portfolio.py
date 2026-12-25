"""Scientific allocation with shared measurements and separately commissioned objectives."""
from functools import cache
from pathlib import Path
from itertools import combinations,product
import json,sys,math
import numpy as np
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/'cycle-469'))
from investigator import load_digits,train_test_split,patches,terminal,H,P,PRICE
from sklearn.datasets import load_wine

class Task:
    def __init__(self,x,y,train,test,grades):
        self.x=x;self.y=y;self.train=train;self.test=test;self.grades=grades
        self.sites=x.shape[1];self.k=grades.shape[1]

    @cache
    def counts(self,h,fit=True):
        ids=self.train if fit else self.test
        for j,v in h:ids=ids[self.x[ids,j]==v]
        return np.bincount(self.y[ids],minlength=self.k)

    @cache
    def next(self,h):
        n=self.counts(h).sum()
        available=[]
        for j in range(self.sites):
            if any(old==j for old,_ in h):continue
            child=tuple(tuple(sorted((*h,(j,v)))) for v in (0,1))
            n1=self.counts(child[1]).sum()
            if 0<n1<n:available.append((j,n1/n,child))
        return available

    @cache
    def act(self,h,kind):
        c=self.counts(h);u=H if kind=='H' else P
        vals=u[self.grades]@c
        a=int(vals.argmax())
        return a,vals[a]/sum(c)

def tasks():
    digit=load_digits()
    tr,te=train_test_split(np.arange(len(digit.target)),test_size=597,stratify=digit.target,random_state=469)
    levels=json.loads((ROOT.parent/'cycle-469/successor.json').read_text())['thresholds']
    dig=Task(patches(digit.images)>levels,digit.target,tr,te,terminal(np.arange(10)))
    wine=load_wine()
    tr,te=train_test_split(np.arange(len(wine.target)),test_size=68,stratify=wine.target,random_state=2469)
    levels=json.loads((ROOT.parent/'cycle-469/second-successor.json').read_text())['thresholds']
    z=np.arange(3);gr=np.array([np.ones(3,int),*[2*(z!=i) for i in z],*[3*(z==i) for i in z]])
    return [dig,Task(wine.data>levels,wine.target,tr,te,gr)]

def infer(task):
    lo,hi=0.,math.inf;checks=0;limiters={}
    @cache
    def visit(h,d):
        nonlocal lo,hi,checks
        options=[(task.act(h,'H')[1],0.,'stop')]
        if d:
            for j,p,child in task.next(h):
                a,b=[visit(s,d-1) for s in child]
                options.append(((1-p)*a[0]+p*b[0],1+(1-p)*a[1]+p*b[1],j))
        best=options[0]
        for q in options[1:]:
            if q[0]-PRICE*q[1]>best[0]-PRICE*best[1]+1e-12:best=q
        for i in options:
            g=best[0]-i[0];cost=PRICE*(best[1]-i[1]);checks+=1
            if g>1e-12 and cost/g>lo:
                lo=cost/g;limiters['lo']=[h,d,best,i]
            if g< -1e-12 and cost/g<hi:
                hi=cost/g;limiters['hi']=[h,d,best,i]
        return best[:2]
    for d in (1,2,3):visit((),d)
    return dict(lo=lo,hi=hi,checks=checks,states=visit.cache_info().currsize,limiters=limiters)

def compile_joint(labs,w,kind='H',restrict=None):
    @cache
    def solve(h0,h1,d):
        hs=(h0,h1)
        (a,g),(b,k)=[lab.act(h,kind) for lab,h in zip(labs,hs)]
        best=(g,k,0.);tr=('act',a,b)
        if d:
            for site,lab in enumerate(labs):
                if restrict is not None and site!=restrict:continue
                for j,p,child in lab.next(hs[site]):
                    branches=[]
                    for s in child:
                        changed=list(hs);changed[site]=s
                        branches.append(solve(*changed,d-1))
                    v=tuple((1-p)*x+p*y for x,y in zip(branches[0][0],branches[1][0]))
                    v=(v[0],v[1],v[2]+1)
                    if v[0]+w*v[1]-PRICE*v[2]>best[0]+w*best[1]-PRICE*best[2]+1e-12:
                        best=v;tr=('read',site,j,branches[0][1],branches[1][1])
        return best,tr
    val,tr=solve((),(),3)
    return val,tr

def replay(labs,tr,fit=False,override=None):
    # Sum leaf outcomes over all independent pairs, including test branches.
    result=np.zeros(5)
    def walk(node,hs,depth):
        if node[0]=='read':
            _,s,j,*sons=node
            for v,son in enumerate(sons):
                nh=list(hs);nh[s]=tuple(sorted((*hs[s],(j,v))))
                walk(son,nh,depth+1)
            return
        counts=[lab.counts(h,fit) for lab,h in zip(labs,hs)]
        mass=counts[0].sum()*counts[1].sum()
        if not mass:return
        grades=[lab.grades[lab.act(h,override)[0] if override else act] for lab,h,act in zip(labs,hs,node[1:])]
        row=[u[g]@c/c.sum() for u in (H,P) for g,c in zip(grades,counts)]
        result[:]+=mass*np.array([*row,depth])
    walk(tr,[(),()],0)
    sizes=[len(lab.train if fit else lab.test) for lab in labs]
    return result/np.prod(sizes)

if __name__=='__main__':
    labs=tasks()
    info=infer(labs[1])
    print(info)
    for w in [info['lo']+1e-5,1,min(10.,info['hi']-1e-5)]:
        val,tr=compile_joint(labs,w);print(w,val,tr)
