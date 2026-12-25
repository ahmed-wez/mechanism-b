"""Compile diagnostic programs by active calibration of a shared optical test channel."""
from functools import cache
from itertools import combinations
from fractions import Fraction as F
import json

# Channel returns a single flag. Both candidates read a single illuminated fault correctly.
def signal(law,mask,faults):
    k=(mask&faults).bit_count()
    return int(k>0 if law=='any' else k==1)
def targets(n):
    return tuple(i for i in range(1<<n) if i.bit_count()<=2)
def surface(laws,n):
    return tuple((law,f) for law in laws for f in targets(n))
def solve(laws,n,goal,only_singles=False):
    worlds=surface(laws,n)
    masks=[i for i in range(1,1<<n) if not only_singles or i.bit_count()==1]
    # Equivalent (signature, scientific answer) rows may occur with different prior weights.
    answers=[(bool(f) if goal=='alarm' else f) for _,f in worlds]
    observations=[[signal(law,q,f) for law,f in worlds] for q in masks]
    obs=[sum(1<<i for i,v in enumerate(row) if v) for row in observations]
    by={a:sum(1<<i for i,x in enumerate(answers) if x==a) for a in set(answers)}
    @cache
    def visit(active):
        for a,s in by.items():
            if not active&~s:return 0,('end',a)
        best=None
        for q,pos in zip(masks,obs):
            left,right=active&~pos,active&pos
            if not left or not right:continue
            x,l=visit(left);y,r=visit(right)
            cost=active.bit_count()+x+y
            if best is None or cost<best[0]:best=cost,(q,l,r)
        return best
    total,tree=visit((1<<len(worlds))-1)
    return tree,F(total,len(worlds)),visit.cache_info().misses
def run(tree,law,f):
    steps=0
    while tree[0]!='end':
        tree=tree[1+signal(law,tree[0],f)];steps+=1
    return tree[1],steps
def calibration():
    # Parent chooses lit subsets of a known three-tile board with faults at 0 and 1.
    laws=('any','single')
    q=max(range(1,8),key=lambda m:len({signal(l,m,3) for l in laws}))
    return q,{signal(l,q,3):l for l in laws}
def main():
    laws=('any','single');q,decode=calibration()
    out={'standard_mask':q,'families':{}}
    for n,task in [(3,'alarm'),(4,'map')]:
        name=f'{n}_{task}'
        robust,blind,effort=solve(laws,n,task)
        _,singleton,_=solve(laws,n,task,True)
        rows={};plans={}
        for true in laws:
            inferred=decode[signal(true,q,3)]
            tree,cost,states=solve((inferred,),n,task)
            child=json.loads(json.dumps(tree))
            plans[true]=child
            tally=[run(child,true,f) for f in targets(n)]
            assert all(answer==(bool(f) if task=='alarm' else f) for f,(answer,_) in zip(targets(n),tally))
            assert F(sum(s for _,s in tally),len(tally))==cost
            rows[true]=dict(reads=str(cost),states=states)
        errors={}
        for l in laws:
            other=next(k for k in laws if k!=l)
            errors[l]=sum(run(plans[l],other,f)[0]!=(bool(f) if task=='alarm' else f) for f in targets(n))
        out['families'][name]=dict(informed=rows,blind=str(blind),blind_states=effort,
             singles=str(singleton),stale_errors=errors,plans=plans)
    return out
if __name__=='__main__':print(json.dumps(main(),indent=1))
