"""Compare complete arrangements including the direct reader, full delegation and self-finance."""
from fractions import Fraction as F
import json
from acquisition import evaluated_choices,ERROR,READ_COST

def run():
    n=3
    rows=[[(1,0)],[(1,0)],[(0,1)]]
    # Add a payment of one on each below report, on top of outside above revenue.
    neutral=[[tuple(value+(1-value) for value in job) for job in group] for group in rows]
    trial=evaluated_choices(neutral,[F(1,3)]*3)
    assert trial['strict'] and trial['follow']-trial['blind']==F(1,8)
    arrangements={}
    for name,fixed,neutralize,stake,inquiry_by,accuracy in [
        ('whole_batch',F(5,2),False,F(5,2),'operator',1-ERROR),
        ('separate_compensated',F(1,2),True,F(1),'operator',1-ERROR),
        ('recipient_same_noisy_read',F(2),False,0,'recipient',1-ERROR),
        ('issuer_binding_instruction',F(2),False,0,'none',F(1))]:
        expected_bonus=F(3,2)*neutralize
        seller=F(3,2)+fixed+expected_bonus-stake*(1-accuracy)-3
        buyer=4*n*(accuracy-F(1,2))-fixed-expected_bonus-F(1,2)*stake/4
        if inquiry_by=='operator': seller-=READ_COST
        elif inquiry_by=='recipient': buyer-=READ_COST
        arrangements[name]=dict(seller_increment=str(seller),buyer_increment=str(buyer),
            maximum_customer_cash=str(fixed+3*neutralize+(F(1,2) if stake else 0)
                                      +(READ_COST if inquiry_by=='recipient' else 0)),
            founder_bond='4' if stake else '0')
    return arrangements
if __name__=='__main__': print(json.dumps(run(),indent=2))
