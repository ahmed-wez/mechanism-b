"""Allow coalitions, shared downstream pilots, and endogenous delay of other orders."""
import json
from fractions import Fraction as F

def compute(n,delay):
    # Six waves. One diagnostic in wave one beats postponement. Other sites
    # can wait at this cost or pool at a half-unit knowledge disadvantage.
    gap=F(3,2)+(n-1)*min(F(1,2),delay)
    absent=lambda k:F(3,4)**k*F(15,16)**(n-k)
    sacrifice=F(3,32)
    # Loss relative to all protected current jobs and future perfect information.
    choices=[k*sacrifice+gap*absent(k) for k in range(n+1)]
    k=min(range(n+1),key=choices.__getitem__)
    private=sacrifice-gap/n*(absent(0)-absent(1))
    # If there was no record, one pilot may miss, independently of all
    # fault arrivals. Others use guaranteed/pooling service.
    initial=lambda k:F(3,4)*(F(n-k,8)+F(k,2))
    misses=lambda k:initial(k)+F(1,2)*absent(k)
    lambda_floor=max(0,(gap*(absent(0)-absent(1))-sacrifice)/(misses(1)-misses(0)))
    return dict(miss_price_for_full_guard=float(lambda_floor),n=n,gap=str(gap),private_guard_gain=float(private),
                joint_best_unguarded=k,joint_cash_advantage_over_all_guard=float(choices[0]-choices[k]),
                all_guard_total_misses=float(misses(0)),joint_best_total_misses=float(misses(k)))

if __name__=='__main__':
    rows={str(delay):compute(20,delay) for delay in (F(0),F(1,100),F(1,10),F(1,2))}
    assert rows['0']['joint_best_unguarded']==0
    assert rows['1/2']['private_guard_gain']>0 and rows['1/2']['joint_best_unguarded']>0
    boundary=(5*F(3,32)/F(15,16)**20-F(3,2))/19
    print(json.dumps(dict(cases=rows,critical_delay=float(boundary)),indent=2))
