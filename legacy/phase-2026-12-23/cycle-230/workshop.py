"""Exact placement synthesis for a two-owner cutting workshop."""
from functools import lru_cache
from itertools import product
from collections import Counter
import json

SHAPES={'D':[(0,0),(1,0)],'I':[(0,0),(1,0),(2,0)],'L':[(0,0),(0,1),(1,1)],
        'O':[(0,0),(0,1),(1,0),(1,1)],'T':[(0,0),(1,0),(2,0),(1,1)],
        'S':[(0,0),(1,0),(1,1),(2,1)]}
BOARDS=((2,3),(2,4),(3,3),(3,4),(4,4))

def placements(board,shape):
    width,height=board
    points=SHAPES[shape]
    masks=set()
    for _ in range(4):
        points=[(-y,x) for x,y in points]
        x0=min(x for x,y in points); y0=min(y for x,y in points)
        normalized=[(x-x0,y-y0) for x,y in points]
        for i in range(width-max(x for x,y in normalized)):
            for j in range(height-max(y for x,y in normalized)):
                masks.add(sum(1<<(i+x+width*(j+y)) for x,y in normalized))
    return tuple(sorted(masks))

state_counts={}

@lru_cache(None)
def patterns(board,f,h):
    tools=[(mask,k) for k,shape in enumerate((f,h)) for mask in placements(board,shape)]
    @lru_cache(None)
    def pack(free):
        if not free:return {0:(0,())}
        first=free & -free
        result=pack(free^first).copy()
        for mask,k in tools:
            if not (mask&first and mask&free==mask):continue
            for n,(v,pattern) in pack(free^mask).items():
                key=n+k;score=v+(k==0)
                if key not in result or score>result[key][0]:
                    result[key]=score,pattern+((k,mask),)
        return result
    answer=pack((1<<(board[0]*board[1]))-1)
    state_counts[board,f,h]=pack.cache_info().misses
    return answer

def solve(b1,b2,f,h):
    p,q=(patterns(b,f,h) for b in (b1,b2))
    outside_f=p[0][0];outside_h=max(q)
    frontier={}
    for i,(a,s1) in p.items():
        for j,(b,s2) in q.items():
            if i+j not in frontier or a+b>frontier[i+j][0]:
                frontier[i+j]=a+b,(s1,s2)
    # Equal-cost delegation, earliest physical decision is the sheet loan.
    high=max(frontier); hpay=frontier[high][0]
    feasible=[(v,n) for n,(v,_) in frontier.items() if n>outside_h]
    best=max(feasible) if feasible else None
    return dict(standalone=[outside_f,outside_h],human=[hpay,high],
                private_commitment=best,frontier=frontier)

def main():
    counts=Counter();examples={}
    for b1,b2,f,h in product(BOARDS,BOARDS,SHAPES,SHAPES):
        if f==h:continue
        res=solve(b1,b2,f,h)
        x,y=res['standalone'];a,b=res['human'];best=res['private_commitment']
        counts['cases']+=1
        if b>y:counts['strict_participation']+=1
        if b>y and a>x:
            counts['human_beats_fallback']+=1
            key='mimic_improves' if best[0]>a else 'mimic_ties'
            counts[key]+=1
            if key not in examples or a-x>examples[key]['advantage']:
                examples[key]=dict(boards=[b1,b2],shapes=[f,h],advantage=a-x,**res)
        if best and best[0]>x:counts['joint_private_and_recipient_gain']+=1
    return dict(counts=counts,examples=examples)
if __name__=='__main__':print(json.dumps(main(),indent=2))
