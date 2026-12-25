"""Optimize the two-investigation continuation and separate harmless and harmful policy classes."""
from functools import lru_cache
from itertools import product
from collections import defaultdict
from pathlib import Path
import json
from investigation import masks

def solve(n,d,budget,zcount,outside,first=None):
    # Bitmask of remaining target locations, bitmask of locations whose future detector was lost.
    # A future fresh z is uniform in [0,zcount). Work left over buys independent binary comparisons
    # at two units each during the second investigation. A spare gives an independent full read.
    all_t=(1<<n)-1
    @lru_cache(None)
    def recurse(pos,lost,b):
        opt={}
        def add(reward,damage,cost,tree):
            kind=bool(damage)
            candidate=(reward,-cost,-damage)
            if kind not in opt or candidate>opt[kind][0]:opt[kind]=(candidate,tree)
        cases=pos.bit_count()
        rebuilt=min(zcount,2**(b//2)) if outside=='reconstruct' else 1
        if outside=='spare':rebuilt=zcount
        for t in range(n):
            if not (pos>>t&1):continue
            damaged=bool(lost>>t&1)
            hits=rebuilt if damaged else zcount
            # Second-stage fallback is only needed if the first target guess might be right.
            # Health is learned at scheduled final read; the fallback runs on all damaged paths.
            comparisons=(rebuilt.bit_length()-1) if outside=='reconstruct' else 0
            add(hits,lost.bit_count(),2*comparisons*lost.bit_count() if damaged else 0,('answer',t,comparisons if damaged else 0))
        fixed=first if pos==all_t and b==budget else None
        if fixed is not None:opt.clear()
        for mode,price in [('contact',1),('optical',2)]:
            if price>b:continue
            for mask in masks(n):
                if fixed is not None and (mode,mask)!=tuple(fixed):continue
                danger=((mask>>d)|(mask<<(n-d)))&all_t if mode=='contact' else 0
                fresh=pos&danger&~lost
                # Four joint technical/erasure observations; never discard a feasible experiment,
                # including an uninformative one that changes the physical apparatus.
                new_lost=lost|fresh
                groups=[]
                for hit,alarm in product(range(2),repeat=2):
                    group=pos&(mask if hit else ~mask)&(fresh if alarm else ~fresh)
                    if group:groups.append((hit+2*alarm,group))
                sub=[list(recurse(g,new_lost&g,b-price).values()) for _,g in groups]
                for combo in product(*sub):
                    reward=sum(v[0] for v,_ in combo)
                    cost=price*cases-sum(v[1] for v,_ in combo)
                    damage=-sum(v[2] for v,_ in combo)
                    add(reward,damage,cost,(mode,mask,{o:tree for (o,_),(_,tree) in zip(groups,combo)}))
        return opt
    return recurse(all_t,0,budget)

def replay(tree,n,d,b,zcount,outside):
    good=lost_count=work=0
    for t,z in product(range(n),range(zcount)):
        node=tree;lost=False;spent=0
        while node[0]!='answer':
            mode,mask,sub=node
            hit=(mask>>t)&1
            alarm=mode=='contact' and not lost and bool(mask>>((t+d)%n)&1)
            node=sub[hit+2*int(alarm)]
            lost=lost or alarm
            spent+=1 if mode=='contact' else 2
        _,guess,tests=node
        if not lost or outside=='spare':pred=z
        else:
            # Predict a representative of the binary-prefix cell identified by real comparisons.
            lo,hi=0,zcount
            for _ in range(tests):
                mid=(lo+hi)//2
                if z<mid:hi=mid
                else:lo=mid
                spent+=2
            pred=lo
        assert spent<=b
        good+=int(guess==t and pred==z);lost_count+=lost;work+=spent
    return good,lost_count,work

def main():
    out={}
    for b in [2,3,4]:
        for z,outside in [(1,'none'),(2,'none'),(8,'none'),(8,'reconstruct'),(8,'spare')]:
            result=solve(8,2,b,z,outside);key=f'{b}-{z}-{outside}';out[key]={}
            for harmful,(v,tree) in result.items():
                good,damaged,work=replay(tree,8,2,b,z,outside)
                assert (good,-work//z,-damaged//z)==v
                out[key][str(harmful)]=dict(joint_correct=good,den=8*z,damage_paths=damaged//z,work_paths=work//z,tree=tree)
            print(key,[(tag,r['joint_correct'],r['damage_paths']) for tag,r in out[key].items()])
    Path('continuation.json').write_text(json.dumps(out,indent=2)+'\n')
if __name__=='__main__':main()
