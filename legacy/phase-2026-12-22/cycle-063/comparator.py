"""Acquire a backed comparison lottery from voluntary choice-only calibration."""
from fractions import Fraction as F
from pathlib import Path
import json

# Each row is one consenting calibration population. Its utility is hidden
# from the designer; the bench exposes only a binding binary choice.
worlds=[(F(2),F(1,4),F(7,4),F(3),F(1)),(F(5),F(1,2),F(4),F(2),F(7))]
delta=F(1,10)
def query(world,field,x):
    if field==2:
        # Choose whether to perform comparable work for x per success.
        return x>=world[field]
    # Choose the good instead of an endowed cash alternative x.
    return world[field]>=x

def calibrate():
    rows=[]
    expected=F(0)
    reserve=F(0)
    for world,s in zip(worlds,(F(3,4),F(1,2))):
        row=[]
        for field in range(5):
            lo,hi=F(0),F(8)
            for _ in range(10):
                mid=(lo+hi)/2
                answer=query(world,field,mid)
                expected+=F(1,4)+int(field==1)
                reserve+=F(1,4)+int(field==1)+max(mid,F(field!=2))
                if field==2:expected+=s*mid*answer
                else:expected+=1 if answer else mid
                if (not answer if field==2 else answer):lo=mid
                else:hi=mid
            row.append((lo,hi))
        rows.append(row)
    return rows,expected,reserve

def certify(rows,a,b):
    gaps=[]
    for (v0,v1),(dup0,dup1),(k0,k1),(a0,a1),(b0,b1) in rows:
        low=a*a0+b*b0;high=a*a1+b*b1
        # At full availability: truth when served and when unmet, then effort.
        gaps.extend((low-dup1-delta,v0-high-delta,low-k1-delta))
    return min(gaps)

def main():
    rows,expected,reserve=calibrate()
    offers=[]
    for i in range(17):
        for j in range(17-i):
            a,b=F(i,16),F(j,16)
            offers.append((certify(rows,a,b),i,j))
    slack,i,j=max(offers)
    safe=[(x,y) for g,x,y in offers if g>0]
    assert slack>0 and not any(min(x,y)==0 for x,y in safe)
    fn=Path(__file__).with_name('comparison-method.json')
    fn.write_text(json.dumps(dict(A=i,B=j,denominator=16,side_gain_bound=str(delta),
                 value_bounds=[[[str(a),str(b)] for a,b in row] for row in rows]))+'\n')
    inherited=json.loads(fn.read_text())
    # Audit all corners of the interval boxes, assigning the actual choice
    # a report-dependent extra payoff. An unseen beneficiary need not reveal type.
    from itertools import product
    count=0
    for row in rows:
        for v,dup,k,good_a,good_b in product(*row):
            reward=F(inherited['A'],16)*good_a+F(inherited['B'],16)*good_b
            for side in (-delta,delta):
                assert v+side>reward>dup+side
                assert reward-side>k
                count+=1
    return dict(expected_reference_outlay=str(expected),sum_ticket_reserves_on_trace=str(reserve),comparisons=100,menus=len(offers),feasible_tickets=safe,selected=(i,j),
                min_certified_slack=str(slack),transfer_corners=count)
if __name__=='__main__':print(json.dumps(main(),indent=2))
