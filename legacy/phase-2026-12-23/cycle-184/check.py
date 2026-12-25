"""Independent catalogue matching and robustness to imprecise early reports."""
import json
from pathlib import Path
from itertools import product
from replay import quarter,scans,best
import numpy as np
truth={5:344.11218,7:479.98746,8:613.17869,10:749.20260,11:885.91042}
p=json.loads(Path('packet.json').read_text())
q={k:scans(*quarter(k),p['width']) for k in range(5,12)}
def run(seeds):
    times=list(seeds);picks=[]
    for x,y in q.values():
        period=np.median(np.diff(times))
        kk=np.maximum(1,np.rint((x-times[-1])/period))
        allowed=(abs(x-times[-1]-kk*period)<4)&(abs((x-p['reference']+p['binary_period']/2)%p['binary_period']-p['binary_period']/2)>.60)
        hit=best(x,y,allowed)
        value=hit[0] if hit and hit[1]>=.45*p['depth'] else None
        if value is not None:times.append(value)
        picks.append(value)
    return picks

def score(picks):
    detected=[v for v in picks if v is not None]
    errors=[min([abs(t-v) for v in detected] or [1e6]) for t in truth.values()]
    tp=sum(d<.35 for d in errors)
    return [tp,len(detected)-tp]
results=json.loads(Path('results.json').read_text())
counts={}
for label,rows in results['chronology'].items():
    counts[label]=score([r['time'] for r in rows])
    assert counts[label][0]==sum(r['match'] for r in rows)
stress={}
for a,b in product([-.5,0,.5],repeat=2):
    stress[str((a,b))]=score(run([71+a,207+b]))
out=dict(independent_counts=counts,rounded_leads_and_half_day_offsets=stress)
Path('checks.json').write_text(json.dumps(out,indent=2))
print(out)
