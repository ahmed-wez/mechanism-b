"""Synthesize shadow tests, repair a compiled update, and price independent runtime admission."""
from pathlib import Path
from functools import lru_cache
from itertools import combinations_with_replacement,permutations
from fractions import Fraction as F
import json,sys
import numpy as np
base=Path(__file__).resolve().parent
sys.path.insert(0,str(base.parent/'cycle-379'))
from renewal import compiler,Scientist,commission,weights,exact_physical_weights,TABLES
pairs=list(combinations_with_replacement(range(5),2))

def inspect(tree,w):
    path='';seen={}
    while tree[0]=='read':
        i=tree[1];v=(int(w)>>i)&1;seen[i]=v
        path+=str(v);tree=tree[2+v]
    return path,seen,tuple(tree[1:3])

def harmmask(w,r):
    return sum((((int(w)>>site)&1)<<a) for a,site in enumerate(r))
def actionmask(a):
    return sum(1<<(x-1) for x in set(a) if x)

def test_suite(tree,worlds,r):
    groups={}
    for w in worlds:
        path,_,_=inspect(tree,w);groups.setdefault(path,[]).append(int(w))
    tests=[]
    for pool in groups.values():
        dp={0:()}
        for w in pool:
            mask=harmmask(w,r)
            for key,seq in list(dp.items()):
                union=key|mask
                if union not in dp or len(seq)+1<len(dp[union]):dp[union]=(*seq,w)
        tests.extend(dp[max(dp)])
    return sorted(tests)

def audit(tree,r,tests,physical):
    groups={}
    for w in range(256):
        path,_,act=inspect(tree,w)
        assert not (actionmask(act)&harmmask(w,r))
        groups.setdefault(path,[]).append(w)
    failed=miss=0;worst=0
    testset=set(tests)
    for pool in groups.values():
        for action in pairs:
            mask=actionmask(action)
            bad=[w for w in pool if mask&harmmask(w,r)]
            physical_cost=sum(int(physical[w]) for w in bad)
            if physical_cost:
                failed+=1
                if testset.isdisjoint(bad):
                    miss+=1;worst=max(worst,physical_cost)
    return dict(dangerous=failed,missed=miss,worst_undetected=worst/int(physical.sum()))

def guard(tree,r,physical):
    # On the known physical support, choose the cheapest pass/veto procedure preserving
    # the submitted brood count. A harmless but unproductive submission can be vetoed.
    groups={}
    total=0
    raw=0
    for w,m in enumerate(physical):
        if not m:continue
        path,seen,act=inspect(tree,w)
        groups.setdefault((path,act),[]).append(w)
        total+=int(m)*len(seen)
        # Direct guard uses no support assumption. Reuse any readings already present.
        sites=sorted({r[a-1] for a in act if a})
        if not any(seen.get(i)==1 for i in sites):
            for i in sites:
                if i in seen:continue
                raw+=int(m)
                if (w>>i)&1:break
    extra=0
    for (_,act),pool in groups.items():
        def flags(w):
            bad=bool(actionmask(act)&harmmask(w,r))
            births=sum((w>>(2*a-2))&1 for a in act if a)
            return bad,births>0 and not bad
        @lru_cache(None)
        def opt(js):
            both=[flags(w) for w in js]
            if not any(h for h,_ in both) or not any(b for _,b in both):return 0
            vals=[]
            for i in range(8):
                l=tuple(w for w in js if not w&(1<<i));rr=tuple(w for w in js if w&(1<<i))
                if l and rr:vals.append(opt(l)+opt(rr))
            return sum(int(physical[w]) for w in js)+min(vals)
        extra+=opt(tuple(pool))
    n=int(physical.sum())
    return dict(original=str(F(total,n)),direct_total=str(F(total+raw,n)),optimal_retrofit=str(F(total+extra,n)))

def run():
    root=Scientist();commission(root,0,17001);child,_=root.build()
    commission(child,1,17002);grand,_=child.build();phys=exact_physical_weights()
    # One parent suite from the original assignment, then twenty-four descendant mandates.
    initial=(1,3,5,7);pt=compiler(weights(root),initial,False,'informed')['tree']
    inherited=test_suite(pt,range(256),initial)
    old=json.loads((base.parent/'cycle-380/prices.json').read_text());out=[]
    for row in old:
        r=tuple(row['pair']); packet=compiler(weights(grand),r,False,'informed');tree=packet['tree']
        sets=dict(parent=inherited,archive=sorted(grand.archive),renewed=test_suite(tree,range(256),r))
        checks={k:audit(tree,r,v,phys) for k,v in sets.items()}
        assert checks['renewed']['missed']==0
        data=guard(row['private_program'],r,phys)
        assert F(data['original'])==F(row['private_reads'])
        assert F(data['optimal_retrofit'])>=F(row['safe_reads'])
        out.append(dict(assignment=r,tree=tree,tests=sets,audit=checks,guard=data,joint=row['safe_reads']))
    return out
if __name__=='__main__':print(json.dumps(run(),indent=1))
