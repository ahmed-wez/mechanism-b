"""Independent exhaustive zero-error and secondary-return checks on all 65,536 history encoders."""
from pathlib import Path
from itertools import product
from fractions import Fraction as F
import json
import numpy as np
import sys
here=Path(__file__).resolve().parent
sys.path.insert(0,str(here.parent/'cycle-181'))
from selection import worlds
_,m,h,v=worlds(2)
enc=(np.arange(65536)[:,None]>>np.arange(16))&1
rows=json.loads((here/'results.json').read_text())['results']
for fault in (False,True):
    z=np.column_stack([v,np.where(h==0,2,np.where(fault&(v==1),0,v))])
    valid=np.ones(len(enc),bool)
    score=np.zeros(len(enc),int)
    for bit,obs in product(range(2),range(3)):
        mult=(z==obs).sum(1)
        seen=enc==bit
        valid &= ~((seen@(mult*(h==0))>0)&(seen@(mult*(h==1))>0))
        mass=m.sum(1)*mult
        score+=np.maximum(seen@(mass*(v==0)),seen@(mass*(v==1)))
    value=F(int(score[valid].max()),8192)
    assert str(value)==rows[6*int(fault)]['best']['secondary']
    print(fault,valid.sum(),value)
