"""Identify a frontier-composition procedure on small jobs; execute it on larger ones."""
import json
from functools import lru_cache
from itertools import product
from pathlib import Path
from workshop import BOARDS,SHAPES,patterns,placements,state_counts

RULES=('at_left','at_right','balanced','flexible')
def merge(left,right,rule):
    out={}
    for i,f in left.items():
        for j,g in right.items():
            if rule=='at_left' and j or rule=='at_right' and i:continue
            if rule=='balanced' and abs(i-j)>1:continue
            out[i+j]=max(out.get(i+j,-1),f+g)
    return out

def direct(boards,f,h,counter=None):
    # No frontier composition: one global free-cell mask and one placement search.
    options=[];offset=0
    for board in boards:
        for k,shape in enumerate((f,h)):
            options.extend((k,m<<offset) for m in placements(board,shape))
        offset+=board[0]*board[1]
    @lru_cache(None)
    def visit(free):
        if not free:return {0:0}
        bit=free&-free
        out=visit(free^bit).copy()
        for k,m in options:
            if m&bit and m&free==m:
                for n,v in visit(free^m).items():
                    out[n+k]=max(out.get(n+k,-1),v+(k==0))
        return out
    answer=visit((1<<offset)-1)
    if counter is not None:counter.append(visit.cache_info().misses)
    return answer

def profile(board,f,h):
    return {n:v for n,(v,_) in patterns(board,f,h).items()}

def run():
    candidates=list(RULES);experiments=[]
    for b1,b2,h in product((*BOARDS[:3],(1,2)), (*BOARDS[:3],(1,2)), ('S','O')):
        left,right=(profile(b,'D',h) for b in (b1,b2))
        proposals={rule:merge(left,right,rule) for rule in candidates}
        if len({tuple(sorted(p.items())) for p in proposals.values()})<2:continue
        obs=direct((b1,b2),'D',h)
        candidates=[r for r in candidates if proposals[r]==obs]
        experiments.append(dict(boards=[b1,b2],requested=h,survivors=candidates))
    assert candidates==['flexible']
    method=json.loads(json.dumps(candidates))[0]
    tests=0
    joint_states=[];merge_pairs=0;used=set()
    for b1,b2 in product(BOARDS[4:],BOARDS[:4]):
        for f,h in product(SHAPES,repeat=2):
            if f==h:continue
            left,right=(profile(b,f,h) for b in (b1,b2))
            merge_pairs+=len(left)*len(right)
            used.update(((b1,f,h),(b2,f,h)))
            assert merge(left,right,method)==direct((b1,b2),f,h,joint_states)
            tests+=1
    return dict(experiments=experiments,compiled_rule=method,held_out_jobs=tests,joint_states=sum(joint_states),single_states_cold=sum(state_counts[key] for key in used),merge_pairs=merge_pairs)
if __name__=='__main__':print(json.dumps(run(),indent=2))
