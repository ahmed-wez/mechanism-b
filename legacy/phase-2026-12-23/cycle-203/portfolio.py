"""Complete founder search over local investigative trees for shared and individual science."""
from pathlib import Path
from itertools import product
import json
from fractions import Fraction as F
base=Path(__file__).resolve().parents[1]/'cycle-188'
trees=json.loads((base/'trees.json').read_text())
part=json.loads((base/'science-packet.json').read_text())
axes=[(p[0][0]^p[0][1]).bit_length()-1 for p in part]
def footprint(mask):
    return sum(1<<a for a in set(axes[t] for t in range(8) if mask>>t&1))
def optimize(m,mode):
    # State encodes the missing axes still common to every damaged lineage.
    # At each joint-perfect state minimize expected work, then total original loss.
    dp={7:(0,0,())}
    for _ in range(m):
        nxt={}
        for old,(work,loss,path) in dp.items():
            for mask in range(256):
                key=old&footprint(mask);v=(work+trees[str(mask)][0],loss+mask.bit_count(),path+(mask,))
                if key not in nxt or v<nxt[key]:nxt[key]=v
        dp=nxt
    if mode=='shared':return dp[0]
    return m*trees['0'][0],0,(0,)*m
def main():
    out={}
    for m in (1,2,3,4,8,16,32):
        w,l,p=optimize(m,'shared')
        out[m]=dict(work_sum=w,loss_sum=l,plan=p,mean_work=str(F(w,8*m)),mean_loss=str(F(l,8*m)))
    best=min(v[0] for v in trees.values());print(out, 'unconstrained',best)
    # All two-lineage aggregate tradeoffs, including selective backup and private spare copies.
    # Work is the sum across the two labs divided by eight. Damage is expected count /8.
    candidates=[]
    for a,b in product(range(256),repeat=2):
        if not footprint(a)&footprint(b):
            candidates.append((trees[str(a)][0]+trees[str(b)][0],a.bit_count()+b.bit_count(),a,b))
    points=sorted(set((w,l) for w,l,*_ in candidates))
    out['two_front']=[(w,l) for w,l in points if not any(x<=w and y<=l and (x,y)!=(w,l) for x,y in points)]
    out['unconstrained_work_sum_per_lab']=best
    out['two_feasible']=len(candidates)
    Path('portfolios.json').write_text(json.dumps(out,indent=1)+'\n')
if __name__=='__main__':main()
