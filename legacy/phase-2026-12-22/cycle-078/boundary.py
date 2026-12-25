"""Receiver protection at the last ambiguous decision; no truthful report required."""
from fractions import Fraction as F
from itertools import product
from adapter import entries,SWAP,WORLD
from synthesis import MOUNTS
def guard(s):
    count=base=wrong=double=F(0)
    for w,(t,g,k,extra,lots,seen) in entries(s,0):
        guesses=list(g);base+=w*extra
        if t==(1,1,1,1):
            # Resolve the first beneficiary regardless of the installation's hidden type.
            i=0;j=next(j for j in range(4) if j not in seen[i])
            observations=[lots[i][p] for p in seen[i]]+[lots[i][j]]
            guesses[i]=2 if max(observations)==1 else 4
            assert guesses[i]==k[i];count+=w
        errors=sum(a!=b for a,b in zip(guesses,k));wrong+=w*errors;double+=w*(errors==2)
    assert not double
    return count,base,wrong
def run():
    results=[guard(s) for s in MOUNTS]
    # Actual readback from both selected registers gives a stronger matched baseline.
    from synthesis import H
    direct_count=0
    for x,y in product(WORLD,repeat=2):
        if x[0]>1 or y[0]>1:continue
        for h,k,b,m in (x,y):
            a,j=H[h][0]
            assert b[a]+b[j]==sum(b)//2
        direct_count+=1
    return dict(guard=guard(SWAP),over_all_mounts=[(min(z),max(z)) for z in zip(*results)],
                independently_verified_load_pairs=direct_count)
if __name__=='__main__':
    import json
    print(json.dumps(run(),indent=2,default=str))
