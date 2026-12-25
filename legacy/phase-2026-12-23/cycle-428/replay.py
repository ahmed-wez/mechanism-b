"""Directly enumerate sample counts, report randomization, and the final service outcome."""
from fractions import Fraction as F
from math import comb
from pathlib import Path
import json
cfg=json.loads((Path(__file__).resolve().parent/'diagnostic.json').read_text())
def enumerate_case(m,g,law,penalty):
    masses=[F(0),F(0)]
    gains=[F(0),F(0)]
    for k in range(m+1):
        for last in (0,1):
            for y in (0,1):
                # Ordered run: initial pass, m pooled observations, last test and fresh service.
                n=m+3
                pos=1+k+last+y
                likelihood=comb(m,k)*law(pos,n-pos)
                for msg in (0,1):
                    weight=likelihood*(int(last==msg) if k in g else F(1,2))
                    masses[msg]+=weight
                    gains[msg]+=weight*(1 if y else -penalty)
    return masses,gains
def uniform(s,f):return F(1,(s+f+1)*comb(s+f,s))
def private(s,f):return (10*F(3,7)**s*F(4,7)**f+F(6,7)**s*F(1,7)**f)/11
for name,law,k in [('protective',uniform,2),('private mimic',private,1),('private calibrated',uniform,1)]:
    masses,gains=enumerate_case(cfg['n'],cfg['counts'],law,k)
    print(name,'minus,plus masses',[float(m) for m in masses],'conditional gains',[float(a/b) for a,b in zip(gains,masses)])
    if name=='protective':
        assert gains==[F(1,52836),-F(1,52836)]
        print('minimum mismatch on a reported case',float(min(masses)/sum(masses)))
