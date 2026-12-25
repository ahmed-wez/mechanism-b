"""Compile and replay a randomized on-demand acquisition policy for unresolved faults."""
from fractions import Fraction as F
from itertools import product
from math import comb
import json
from pathlib import Path
from replay import matrix,payoff

p,q=F(1,4),F(1,10)
retain=(1-2*p)/(1-2*q)
program=dict(keep_probability=str(retain),missing_output_one='1/2',
             reacquire='before every retained sample after the first while unresolved')
file=Path(__file__).with_name('on_demand.json')
file.write_text(json.dumps(program,indent=2))
r=F(json.loads(file.read_text())['keep_probability'])
for n in (3,8):
    # Sum joint physical/output error laws over all acquisition masks.
    dist=[F(0)]*(1<<n)
    reads=refresh=F(0)
    for mask in range(1<<n):
        k=mask.bit_count()
        mass=r**k*(1-r)**(n-k)
        reads+=mass*k
        refresh+=mass*max(0,k-1)
        for z in range(1<<n):
            wrong=(z&mask).bit_count()
            dist[z]+=mass*q**wrong*(1-q)**(k-wrong)*F(1,2)**(n-k)
    assert all(prob==p**z.bit_count()*(1-p)**(n-z.bit_count()) for z,prob in enumerate(dist))
    print('on demand length,reads,refresh',n,reads,refresh,float(refresh))
    if n==3:
        channel=[[dist[x^y] for y in range(8)] for x in range(8)]
        assert payoff(channel)==F(15,128)
    if n==8:
        saved=refresh*F(234279,1000000)
        print('using six commissioning reads saves expected refreshes',float(saved),
              'expected remaining',float(refresh-saved))
