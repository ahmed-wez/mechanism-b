"""Compile a binary contingent transfer into a skipped-or-performed independent investigation."""
import json
from pathlib import Path
from math import comb
from fractions import Fraction as F
from challenge import N,V,fee,price

def run(schedule=price,initial=1):
    expected=F(0);required=[];records=[]
    for i,v in enumerate(V):
        for j in range(i+1):
            p=F(j,7)
            for first in range(initial+1):
                a,b=schedule[i,j,first],schedule[i,j,first+1]
                u=abs(a-b)/(v-fee)
                # Store contributions from the skipped branch (including its probability).
                skip=min(a,b)-u*fee
                assert (1-u)*fee<=skip<=(1-u)*v
                read=[(z-skip)/u for z in (a,b)] if u else [fee,fee]
                default=skip/(1-u) if u<1 else fee
                for z,y in zip((a,b),read):
                    assert fee<=y<=v and (1-u)*default+u*y==z
                expected+=(comb(initial,first)*p**first*(1-p)**(initial-first))*u/(N*N)
                required.append(u)
                records.append(dict(buyer=i,seller=j,first=first,read_probability=str(u),
                    skip_charge=str(default),read_charges=list(map(str,read))))
    return dict(expected_second_per_trade=str(expected/F(9,16)),
                expected_second_per_case=str(expected),zero_branches=required.count(0),branches=len(required),
                public_instructions=records)
if __name__=='__main__':
    r=json.loads(Path(__file__).with_name('veto.json').read_text())[1]
    schedule={tuple(map(int,k.split(','))):F(v) for k,v in r['prices'].items()}
    print(json.dumps({'binding':run(),'with_veto':run(schedule,2)},indent=2))
