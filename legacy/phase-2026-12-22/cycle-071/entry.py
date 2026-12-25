"""Check pre-signing side deals, including the physical removal or replacement of one press."""
from functools import lru_cache
from fractions import Fraction as F
from itertools import product
import json
from audit import replay
from continuation import contract
from dispatch import bid
@lru_cache(None)
def one(t,a,b):
    unit=80*20**3
    if not t:return int(unit*max(bid*(a+b),contract(3,a,b,16)-contract(3,0,0,16)))
    total=0;size=20**(t-1)
    for i,j in product(range(2),repeat=2):
        best=-1
        for x in range(a+1):
            for y in range(b+1):
                sell=(a+b-x-y)*(unit//4)
                for h,n in product(range(2),repeat=2):
                    aa=x-i*h-j*n;bb=y-(1-i)*h-(1-j)*n
                    if min(aa,bb)<0:continue
                    opts=[(aa,bb)]
                    if aa:opts.append((aa-1,bb+2))
                    if bb:opts.append((aa+2,bb-1))
                    child=max(one(t-1,*z) for z in opts)
                    best=max(best,sell*20*size+16*(size*((3*unit//4)*(h+n)+unit*h)+child))
        total+=best
    assert total%4==0
    return total//4
def main():
    base=[F(x) for x in replay(3,16,0,0)['components']]
    target=[F(x) for x in replay(3,16,1,F(1,4),True)['components']]
    royalty=F(3,8)*target[1]
    shares=(target[0]+royalty-F(29,40),target[1]-royalty+F(5,8),target[2]/4+F(1,10))
    v0=F(replay(3,16,0,0)['total'])
    v01=F(replay(3,16,1,0)['total'])
    v02=F(replay(3,16,0,F(1,4))['total'])
    one_press=F(one(4,2,2),80*20**7)
    savings=v01-sum(shares[:2]);assert savings==F(1,10)
    return dict(owner_slack=str(shares[0]-v0),owner_new_slack=str(shares[0]+shares[2]-v02),
                owner_inc_slack_unrestricted=str(-savings),one_press_value=str(one_press),
                lost_two_press_value=str(v01-one_press),replacement_break_even=str(savings),
                owner_inc_slack_with_replacement_at_one_eighth=str(sum(shares[:2])-max(one_press,v01-F(1,8))),
                newcomer_required_for_status_quo=str((base[1]-target[2])/4))
if __name__=='__main__':print(json.dumps(main(),indent=2))
