"""Compute real resource savings, fixed-charge alternatives, and independent calibration bounds."""
from fractions import Fraction as F
from demand import solve
import json
def run():
    marginal=F(1,16); posted=F(1,4); check=F(1,2)
    no=solve(3,allow_order=False);old=solve(3,price=posted)
    efficient=solve(3,price=marginal)
    retained_profit=(posted-marginal)*old['orders']
    # Settle a public verified transfer after receiving enough deposits for the entire site.
    per_head=old['buyer_loss']-retained_profit
    social=efficient['buyer_loss']
    def threshold(cost,gain):return int(cost//gain)+1
    count=threshold(check,social)
    # Each independent desk previously charged a fixed subscription plus the marginal usage tariff.
    fixed=no['buyer_loss']-social
    # Price midway between the incumbent's forgone aggregate profit and the buyers' reservation.
    # This is a local comparison; below we allow the buyers to share a reference stand.
    payment=(count*fixed+count*no['buyer_loss']-check)/2
    return dict(posted_profit=retained_profit,posted_resource_loss=per_head,
                independent_outside=no['buyer_loss'],optimal_sealed_resource_loss=social,
                best_sealed_subscription=fixed,threshold_vs_posted=threshold(check,per_head),
                threshold_vs_optimized_sealed=count,payment_to_founder=payment,
                founder_gain=payment-count*fixed,buyers_gain=count*(no['buyer_loss']-fixed)-check-(payment-count*fixed),
                joint_outside_upper=F(5,3)*check,
                founder_verified_fee_cap=F(2,3)*check,
                maximum_receipt_fees_until_revelation=posted)
if __name__=='__main__':print(json.dumps(run(),indent=2,default=str))
