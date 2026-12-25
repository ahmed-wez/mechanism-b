"""Optimize enrollment as well as querying; check selection and supplier deviations."""
import json
from fractions import Fraction as F
from incentive import trial

if __name__=='__main__':
    results={}
    for price in (F(0),F(1,256),F(1,128),F(1,64),F(1,32)):
        rows=[(trial(g,6,k)['net']-k*price,k,g) for k in range(36) for g in (True,False)]
        best,k,g=max(rows)
        results[str(price)]=dict(contacts_reserved=k,guard=g,net=float(best),
                                best_guarded=float(max(r[0] for r in rows if r[2])))
    assert results['1/256']['guard'] and not results['1/128']['guard']
    def observed(prior,high_coverage,low_coverage):
        return (prior*high_coverage,(1-prior)*low_coverage)
    receipt=observed(F(1,2),1,F(1,4))
    assert receipt==observed(F(4,5),F(5,8),F(5,8))
    results['selection']=dict(observed=list(map(str,receipt)),
                              prevalence_bounds=[str(receipt[0]),str(1-receipt[1])])
    # Even granting an assured buyer for each available record, the one-sale
    # fee is below the source's own prevention margin per extra record.
    results['supplier_guard_advantage_lower_bound']=str(F(3,32)-F(3,16)*F(1,4))
    print(json.dumps(results,indent=2))
