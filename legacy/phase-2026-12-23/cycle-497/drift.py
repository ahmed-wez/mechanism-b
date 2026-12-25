"""Paired worlds with the same material/echo transcript and different inherited mandates."""
import json
from pathlib import Path
from lab import group,transform,safe,N
def fingerprint(g,offset):
    frame=tuple(g[(i+offset)%N] for i in range(N))
    marks=transform(65,frame)
    def echoes(i,s):
        return min((frame.index(i)-s)%N,(s-frame.index(i))%N)
    return marks,tuple(echoes(i,s) for s in [0,3] for i in range(N))
bad=0
for g in group:
    shifted=tuple(g[(i+1)%N] for i in range(N))
    assert fingerprint(g,1)==fingerprint(shifted,0)
    mask=transform(safe,g)
    inherited=transform(safe,shifted)
    assert mask^inherited==(1<<N)-1
    bad+=(inherited & ~mask).bit_count()
out=dict(paired_worlds=len(group),wrong_decisions=len(group)*N,adverse_approvals=bad)
Path(__file__).with_name('drift.json').write_text(json.dumps(out)+'\n')
print(out)
