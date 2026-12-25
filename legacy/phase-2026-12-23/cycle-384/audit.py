"""Check universal full-map bounds and corrupted-packet harm independently."""
from itertools import combinations,permutations
from fractions import Fraction as F
import json
from pathlib import Path
root=Path(__file__).resolve().parent
s=json.loads((root/'results.json').read_text())['held_out']
for n in (4,5):
    bad=tot=0
    for m in permutations(range(n)):
        for i,j in combinations(range(n),2):
            altered=list(m);altered[i],altered[j]=altered[j],altered[i]
            for t in range(n):
                for h in range(n):
                    bad+=int(t!=h and m[altered.index(t)]==h);tot+=1
    assert F(bad,tot)==F(2,n*n)
    # Binary decision tree lower bound for q uniform possibilities. A free bit
    # can split six into 0+6,1+5,2+4,3+3; paid binary probes follow.
    def depthsum(q):
        return 0 if q<=1 else q*(q.bit_length()+1)-2**q.bit_length()
    for k,cnt in ((2,2),(3,6)):
        row=s[f'{n}_{k}']['paid_probes']
        assert F(row['repair'])==F(min(depthsum(i)+depthsum(cnt-i) for i in range(cnt+1)),cnt)
        assert F(row['reset'])==F(depthsum(cnt),cnt)
    print(n,'flipped-bit harm:',F(bad,tot),'unrestricted bounds attained')
