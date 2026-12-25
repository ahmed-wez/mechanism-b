"""Deploy the old program through a changed support, with the visible wiring unchanged."""
import json
from fractions import Fraction as F
from pathlib import Path
import sys
here=Path(__file__).resolve().parent
sys.path.insert(0,str(here.parent/'cycle-181'))
from selection import worlds
_,m,h,v=worlds(2)
old=json.loads((here/'successor.json').read_text())['controllers'][0]['best']
matched=common=secondary=0
for i in range(16):
    for z in (v[i],2 if h[i]==0 else 0):
        a,b=old['decode'][str(old['code'][i])+str(z)]
        mass=int(sum(m[i]))
        matched+=mass*int(a==h[i]);common+=int(m[i,a]);secondary+=mass*int(b==v[i])
r={k:str(F(val,8192)) for k,val in [('common_mandate_agreement',matched),('common_physical_success',common),('secondary_success',secondary)]}
(here/'drift.json').write_text(json.dumps(r,indent=2))
print(r)
