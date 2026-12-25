"""Independent backward induction for a full optimal inquiry forced to approve one specimen."""
import json
from fractions import Fraction as F
import numpy as np
import study as s

rows=json.loads((s.here/'results.json').read_text())
checks=0
for i in (6,9,12):
    y=s.bits[s.train,i]
    channels=[k for k in range(13) if k!=i]
    cubes={}
    for j in channels:
        for k in channels:
            if k!=j:
                for b in (0,1):
                    for c in (0,1):
                        here=(s.bits[s.train,j]==b)&(s.bits[s.train,k]==c)
                        cubes[j,b,k,c]=(sum(y&here),sum(~y&here))
    for row in rows[i]['closed']:
        t=F(row['t'])
        raw={key:p*t.denominator-n*t.numerator for key,(p,n) in cubes.items()}
        scores=[];forced=[]
        for j in channels:
            branches=[]
            conditioned=[]
            for b in (0,1):
                constants=[];constrained=[]
                for k in channels:
                    if k==j:continue
                    v=[raw[j,b,k,c] for c in (0,1)]
                    base=sum(max(0,u) for u in v)
                    constants.append(base)
                    chosen=np.where(s.bits[s.test,k],v[1],v[0])
                    constrained.append(base+np.minimum(0,chosen))
                branches.append(max(constants));conditioned.append(np.max(constrained,axis=0))
            scores.append(sum(branches))
            forced.append(np.where(s.bits[s.test,j],branches[0]+conditioned[1],branches[1]+conditioned[0]))
        may=np.max(forced,axis=0)==max(scores)
        assert np.sum(may&~s.bits[s.test,i])==row['false_exposure']
        checks+=len(s.test)
print('Validated constrained-program optimality at',checks,'specimen/weight entries (compared aggregate exposures).')
