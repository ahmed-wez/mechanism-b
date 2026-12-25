"""Fastest safe continuous ramp when a downstream response takes time."""
import json
from fractions import Fraction as F
from pathlib import Path

root=Path(__file__).resolve().parent
rows=json.loads((root/'receiver.json').read_text())['measured_levels']
# Unit-spaced physical thresholds and test grid coincide in this second model.
bands=[(min(r),max(r)+1) for r in rows]
v,tau=4,F(1)
end=max(s for s,d in bands)
arrival=[F(0)]
for j in range(1,end+1):
    bounds=[arrival[-1]+F(1,v)]
    bounds.extend(arrival[s]+tau for s,d in bands if d==j)
    arrival.append(max(bounds))
for s,d in bands:
    assert d>end or arrival[d]>=arrival[s]+tau
responses=[arrival[s]+tau for s,d in bands]
out=dict(arrival=list(map(str,arrival)),release=list(map(str,responses)),
         mean=str(sum(responses)/len(responses)),worst=str(max(responses)))
(root/'ramp.json').write_text(json.dumps(out,indent=2)+'\n')
print(out)
