"""Reconstruct two-type joint law independently by tabulating observed routes."""
import sys,json
from fractions import Fraction as F
import numpy as np
from transmit import data,PLANS
a,f=data(sys.argv[1])
for row,case in zip(json.load(open('results.json')),json.load(open('choice.json'))):
    k=row['k']; y=a[f==k]
    median=np.median(y[:,:2,0],axis=0)
    for view in ('dispatch','full'):
        counts={}
        for parent,i in enumerate(row['plans']):
            p=PLANS[i]
            for c,m in enumerate(row['menu']):
                for bit in (0,1):
                    n=int(np.count_nonzero((y[:,p[0],0]>=median[p[0]])==bit))
                    observation=(c,m[p[1+c*2+bit]])+((p[0],bit) if view=='full' else ())
                    counts.setdefault(observation,[0,0])[parent]+=n
        for q in (F(1,5),F(1,2),F(4,5)):
            initial=[q,1-q];joint=[[F(0),F(0)],[F(0),F(0)]]
            for ns in counts.values():
                masses=[p*n/(2*len(y)) for p,n in zip(initial,ns)]
                if sum(masses):
                    for i in range(2):
                        for j in range(2):
                            joint[i][j]+=masses[i]*masses[j]/sum(masses)
            b=joint[1][0]/(1-q)
            h=joint[0][1]/q
            assert 0<=b<=q and 0<=1-b-h<=1 and (1-q)*b==q*h
            if q==F(1,2):assert str(b)==row['detail'][view]['b']
    assert case['scores']['copy_H']==case['scores']['delegate']
    assert case['scores']['direct_validation'][0][1]>=max(v[0][1] for v in case['scores'].values())-1e-12
print('Passed independent rational joint-law enumeration for 18 channel/prior combinations and all matched delegate and validation-choice checks.')
