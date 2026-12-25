"""Before-use and late disclosure with bounded working cash and independently counted outcomes."""
from collections import defaultdict
from fractions import Fraction as F
from adapter import entries,SWAP
from synthesis import MOUNTS,probe
import json
def run():
    honest=set()
    for s in MOUNTS:
        if probe(s,1,2):
            for _,(t,g,k,*_) in entries(s,0):honest.add((t,k))
    by=defaultdict(lambda:[F(0),F(0),F(0)])
    for w,(t,g,k,*_) in entries(SWAP,0):
        row=by[t];row[0]+=w;row[1]+=w*((t,k) not in honest);row[2]+=w*all(a!=b for a,b in zip(k,g))
    power=sum(v[1] for v in by.values());assert power==F(1,108)
    cost=F(1,2);gain=F(1);bond=F(60)
    late_charge=late_file=bad=F(0)
    for t,(p,detect,risk) in by.items():
        if p*cost<=bond*detect:
            late_charge+=p*cost;late_file+=p
        else:
            late_charge+=bond*detect;bad+=risk
    leaf=by[1,1,1,1]
    assert bad==F(1,1296) and leaf[1]==leaf[2]
    fees=[]
    for q in (F(1),F(1,4),F(1,1000)):
        need=min(gain,cost/q)/power
        fees.append(dict(use=q,report_existing=cost/(q*power),safe_or_decline=need,
                         fixed_readiness_fee=min(gain,cost)/(q*power)))
    return dict(clean_detection=power,filing_cost=cost,bond=bond,front_filing_optimal=cost<bond*power,
                late_filing_rate=late_file,late_expected_cost=late_charge,late_joint_risk=bad,
                dangerous_record_mass=leaf[0],late_detection_given_record=leaf[1]/leaf[0],
                late_cost_threshold=cost*leaf[0]/leaf[1],thresholds=fees)
if __name__=='__main__':print(json.dumps(run(),indent=2,default=str))
