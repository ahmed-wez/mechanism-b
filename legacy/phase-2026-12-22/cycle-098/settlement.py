"""Exercise a single-use reservation with pre-funded cash caps and rival scientific jobs."""
import json,sys
from pathlib import Path
from fractions import Fraction as F
from noise import C,V
sys.path.insert(0,str(Path(__file__).resolve().parent.parent/'cycle-095'))
from replay import read_rows,above

R=F(7,8); TIP=F(1,64); KEEP=F(1,32); METER=F(1,128)

def terms(cap,visible):
    return min(cap-METER,R-visible+TIP+KEEP*visible)

def decide(cap,alternatives):
    # (public booking value, unmetered proceeds). Keeping the original always pays R.
    options=[(R,None)]
    for index,(visible,side) in enumerate(alternatives):
        options.append((visible+side+terms(cap,visible),index))
    return max(options,key=lambda x:x[0])

def run():
    records=read_rows('oxford')
    completed=retained=verified_reports=0
    welfare=F(0)
    for j,c in enumerate(C):
        available=7-j
        alts=[(F(a,8),F(0)) for a in range(available+1)]
        for v in V:
            responses=[]
            for cap in V:
                earnings,out=decide(cap,alts)
                responses.append(v-terms(cap,alts[out][0])-METER if out is not None else F(0))
            gain,out=decide(v,alts)
            assert max(responses)==responses[V.index(v)]
            assert (out is not None)==(v>c)
            if out is None:
                retained+=1
                assert gain==R
                continue
            assert out==available
            # Execute exactly one batch. Each booked client escrows one eighth. Release it
            # only on lodging its contracted month-specific rainfall comparison.
            invoices={month:F(1,8) for month in range(1,out+1)}
            deposits=sum(invoices.values(),F(0))
            paid=F(0)
            for month,amount in invoices.items():
                label,normal=above(records,'rain',2022,month,1991)
                assert label==int(30*records[2022,month]['rain']>
                                  sum(records[y,month]['rain'] for y in range(1991,2021)))
                paid+=amount;verified_reports+=1
            seller_fee=terms(v,paid)
            buyer_refund=v-seller_fee-METER
            assert buyer_refund>=0 and paid==deposits
            assert paid+seller_fee+METER+buyer_refund==deposits+v
            assert gain==paid+seller_fee and gain>R
            completed+=1;welfare+=v-c-METER
    # Identical zero visible receipts, spare private customer worth R.
    hidden=[(F(0),R)]
    hi,lo=V[-1],V[0]
    assert decide(hi,hidden)[1]==decide(lo,hidden)[1]==0
    return dict(trades=completed,original_kept=retained,scientific_comparisons=verified_reports,
                total_net_gains_per_case=str(welfare/64),hidden_high_bid_debit=str(terms(hi,0)+METER),
                hidden_low_bid_debit=str(terms(lo,0)+METER),
                hidden_shading_gain=str(terms(hi,0)-terms(lo,0)))
if __name__=='__main__':print(json.dumps(run(),indent=2))
