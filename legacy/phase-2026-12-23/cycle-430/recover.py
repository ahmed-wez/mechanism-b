"""Synthesize a guaranteed law-recovery experiment with a per-world one-damage limit."""
from pathlib import Path
from functools import lru_cache
import json
from plant import worlds,move
root=tuple((w,s,0) for w,(_,_,s) in enumerate(worlds))
@lru_cache(None)
def possible(state,depth):
    laws={worlds[w][:2] for w,_,_ in state}
    if len(laws)==1:return {'law':list(laws.pop())}
    if (1<<depth)<len(laws) or depth==0:return None
    for a in ('read','B','A'):
        if a=='read':
            groups=[tuple(row for row in state if (row[1]==0)==z) for z in (False,True)]
            if not all(groups):continue
            left=possible(groups[0],depth-1)
            if left is None:continue
            right=possible(groups[1],depth-1)
            if right is not None:return [a,left,right]
        else:
            nxt=tuple((w,move(w,s,a),h+int(a=='B' and move(w,s,a)!=s)) for w,s,h in state)
            if nxt==state or any(h>1 for _,_,h in nxt):continue
            child=possible(nxt,depth-1)
            if child is not None:return [a,child]
    return None
for depth in range(1,21):
    tree=possible(root,depth)
    if tree is not None:break
assert tree is not None
path=Path(__file__).resolve().with_name('recovery.json')
path.write_text(json.dumps(tree,indent=2)+'\n')
print('minimum worst-case operations at damage cap one:',depth,'memo states',possible.cache_info().currsize)
