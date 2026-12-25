"""Bayesian comparison of knowing a changing plant and causing its state to be predictable."""
from itertools import product
from functools import lru_cache
from collections import Counter
from fractions import Fraction as F
from pathlib import Path
import json
here=Path(__file__).resolve().parent
worlds=list(product((-1,1),range(3),range(3)))
initial=tuple((w,s) for w,(_,_,s) in enumerate(worlds))
def move(w,s,a):
    d,b,_=worlds[w]
    if a=='A':return (s+d)%3
    if a=='B' and s==b:return (s+1)%3
    return s
def response(w,s,word):
    for a in word:s=move(w,s,a)
    return s
# 3 live queries and 12 fresh standard queries. Terminal statistics are numbers correct
# summed across compatible worlds, averaging the uniformly drawn query separately.
@lru_cache(None)
def terminal(state):
    def correct(cases):return max(Counter(cases).values())
    live=sum(correct(response(w,s,q) for w,s in state) for q in ('','A','AA'))
    twin=sum(correct(response(w,worlds[w][2],q) for w,s in state) for q in ('','A','AA'))
    fresh=sum(correct(response(w,start,q) for w,s in state)
              for start,q in product(range(3),('A','B','AB','BA')))
    return live,twin,fresh
# Value for service = 1 per correct forecast, action cost 1/64, damage cost k/4.
# Common denominator 192 for either service. Keep integer arithmetic.
def design(budget,task,k,observe=True):
    @lru_cache(None)
    def best(state,left):
        l,t,f=terminal(state)
        # fields: successes for live/twin/standard, injuries, operations, controller.
        outcome=(l,t,f,0,0,'stop')
        def key(v):
            l,t,f,h,c,_=v
            score=(64*l if task=='live' else 16*f)-48*k*h-3*c
            return score,-h,-c
        if left==0:return outcome
        for a in ('A','B','read'):
            if a=='read':
                if not observe:continue
                parts=[tuple((w,s) for w,s in state if (s==0)==bit) for bit in (False,True)]
                if not all(parts):continue
                subs=[best(p,left-1) for p in parts]
                v=tuple(sum(sub[i] for sub in subs) for i in range(5))
                candidate=(*v[:4],v[4]+len(state),[a,*[sub[-1] for sub in subs]])
            else:
                nxt=tuple((w,move(w,s,a)) for w,s in state)
                if nxt==state:continue
                h=sum(s!=u for (_,s),(_,u) in zip(state,nxt)) if a=='B' else 0
                v=best(nxt,left-1)
                candidate=(*v[:3],v[3]+h,v[4]+len(state),[a,v[-1]])
            if key(candidate)>key(outcome):outcome=candidate
        return outcome
    return best(initial,budget)
if __name__=='__main__':
    saved={}
    for task,k,observe in [('live',0,False),('live',0,True),('live',2,True),('fresh',0,True),('fresh',2,True)]:
        for budget in (0,3,5,7):
            l,t,f,h,c,tree=design(budget,task,k,observe)
            tag=f'{task}-{k}-{int(observe)}-{budget}'
            saved[tag]=dict(tree=tree,counts=[l,t,f,h,c])
            print(tag,*[str(F(a,b)) for a,b in zip((l,t,f,h,c),(54,54,216,18,18))])
    (here/'programs.json').write_text(json.dumps(saved,indent=2)+'\n')
