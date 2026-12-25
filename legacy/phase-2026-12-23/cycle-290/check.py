"""Independent scalar prequential selection and paired-error identity checks."""
import json,math
from fractions import Fraction
from symmetry import HERE,exact_physical_weights
xs=json.loads((HERE.parent/'cycle-288/results.json').read_text())
out=json.loads((HERE/'transfer.json').read_text())
law=exact_physical_weights().tolist()
for branch,r in zip([b for b in xs['fresh'] if b['method']=='uniform_completion'],out):
    log=xs['stages'][-1]['log']+branch['log']
    counts=[[1]*256 for i in range(2)]
    scores=[[2+(math.log2(255) if d else 0) for d in range(256)] for _ in counts]
    for m,v in log:
        compatible=[w for w in range(256) if w&m==v]
        for i,c in enumerate(counts):
            mass=[0]*256
            for w,n in enumerate(c):mass[w&m]+=n
            den=2*sum(c)
            for d in range(256):
                scores[i][d]-=math.log2((mass[v]+mass[(v^d)&m])/den)
        if m==255:counts[0][v]+=256
        for w in compatible:counts[1][w]+=256//len(compatible)
    best,i,d=min((v,i,d) for i,row in enumerate(scores) for d,v in enumerate(row))
    assert d==r['discovery']['shift']==255 and abs(best-r['discovery']['coded_bits'])<1e-9
    assert all(law[w]==law[w^d] for w in range(256))
    old=r['rows']['retained']
    assert old['fit']['cue_error_tv']==old['deploy']['cue_error_tv']==0
    assert abs(old['deploy']['paired']['cash']-old['deploy']['faithful']['cash']-1/6)<1e-12
print('Reproduced eight scored searches and target-law symmetry.')
