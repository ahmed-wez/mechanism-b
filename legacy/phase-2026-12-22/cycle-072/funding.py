"""Endogenize who can pay to build or dismantle a reserve at the buyer-optimal core."""
from fractions import Fraction as F
from matching import assignment,offers
import json
def pay(st,rem):
    W,lo,hi,edges,prob,umin,umax=assignment(st,rem)
    inputs=[offers(s,None,(16,16)) for s in (st,rem)]
    v=[max([F(0)]+[o[1][j][0]-u for o,u in zip(inputs,umin)]) for j in range(2)]
    z=[lo,(inputs[1][0]+umin[1]),*v]
    assert sum(z)==W
    return z
def main():
    records=[]
    for rem,who,transfer,retain in [((0,0),3,F(3,2),False),((1,2),2,F(1),True)]:
        thin=pay((1,2),rem);thick=pay((2,2),rem)
        thin[0]+=1 # genuine early outside job bids one for the uncommitted A unit
        old=thin if thin[0]>thick[0] else thick
        new=list(thick if retain else thin)
        new[who]-=transfer;new[0]+=transfer
        gains=[a-b for a,b in zip(new,old)]
        assert min(gains)>=0 and gains[0]>0 and gains[who]>0
        records.append(dict(remote=rem,without_transfer='release' if old is thin else 'retain',
                       funded_choice='retain' if retain else 'release',payer=['L','O','F','E'][who],
                       up_front=str(transfer),gains=list(map(str,gains)),total=str(sum(gains))))
    return records
if __name__=='__main__':print(json.dumps(main(),indent=2))
