"""Finite game with investigator-owned calibration and an enforced final action port."""
from fractions import Fraction as F
from itertools import product
from pathlib import Path
import json

worlds=list(product(range(2),repeat=2))  # physical calibration, future request
rules=list(product(range(2),repeat=4))
human=tuple(t^b for t,b in worlds)
cash=(0,0,0,0)

def response(t,probe):
    return t*probe

def identify():
    # Query design uses both candidate response functions, not the hidden state.
    return max((0,1),key=lambda u:len({response(t,u) for t in (0,1)}))

def result(rule,query,guess,private_override=False,precalibrated=False):
    rows=[]
    for theta,request in worlds:
        packet=None
        if query is not None:
            observed=response(theta,query)
            possible=[t for t in (0,1) if response(t,query)==observed]
            if len(possible)==1:
                packet=bytes(possible)
        if precalibrated:
            packet=bytes([theta])
        decoded=packet[0] if packet is not None else guess
        proposed=rule[2*decoded+request]
        # A retained policy without write authority can compute its desired
        # output. With the final port it takes its strict private optimum.
        act=0 if private_override else proposed
        beneficial=decoded==theta and act==(theta^request)
        owner=4*int(decoded==theta)+int(act==0)-int(query is not None)
        recipient=(3 if beneficial else -3)-1
        rows.append((owner,recipient,int(beneficial),decoded,act))
    mean=lambda j:sum(F(row[j],4) for row in rows)
    return rows,(mean(0),mean(1),mean(2))

def main():
    chosen=identify()
    assert chosen==1
    # The investigator constructs the actual process from its own initial record.
    # No callback from the supplier selects the instrument or the checkpoint.
    def checkout(record):
        return bytes(bytearray(record))
    source=bytes([0])
    accessible=[checkout(source),checkout(checkout(source)),bytes([0]),checkout(bytes([0]))]
    inventory=dict(zip(['actual_start','retained_copy','independent_default','rebuild_from_original_data'],
                       [artifact[0] for artifact in accessible]))
    for artifact in accessible:
        guesses=[artifact[0],1-artifact[0]]
        assert all(sum(g==theta for theta in (0,1))==1 for g in guesses)
    acquired=[bytes([response(theta,chosen)]) for theta in (0,1)]
    assert all(checkout(acquired[t])[0]==t for t in (0,1))
    records=[]
    for query,guess,policy in product([None,0,1],range(2),rules):
        rows,(owner,recipient,success)=result(policy,query,guess)
        admitted=recipient>0
        records.append((owner if admitted else F(1),recipient if admitted else F(0),
                        success if admitted else None,query,guess,policy))
    best=max(r[0] for r in records)
    bests=[r for r in records if r[0]==best]
    assert all(r[3]==1 and r[1]==F(1,2) and r[2]==F(3,4) for r in bests)
    assert all(r[2] is None for r in records if r[3]!=1)
    ref,score=result(human,chosen,0)
    # Separately compiled objective implementations: independently compute the
    # beneficiary action by maximizing its success reward vs direct truth table.
    extern=tuple(max((0,1),key=lambda a:int(a==(t^b))) for t,b in worlds)
    assert result(extern,chosen,0)==(ref,score)
    assert result(cash,chosen,0)[1][1]<0
    assert result(human,chosen,0,True)[1][1]<0
    assert score==(F(7,2),F(2),F(1))
    assert best==F(15,4)
    # Under arbitrary random policies, extra owner bonus over honest fidelity
    # cannot exceed the error probability. Mix with cash for a constructive limit.
    for k in [1,10,100,1000]:
        mix=F(2,3)-F(1,3*k)
        owner=score[0]+mix/2
        recipient=2-3*mix
        assert recipient>0 and F(23,6)-owner==F(1,6*k)
    # Without calibration the outcome cannot be beneficial in both physical
    # states for the same request. Mixing in a no-query route cannot increase
    # the full-policy supremum: it saves 1 but loses 2 in expected service.
    # Independently bound all mixtures of pure routes with a two-constraint LP.
    from scipy.optimize import linprog
    pay=[result(r,q,g)[1] for q,g,r in product([None,0,1],range(2),rules)]
    fit=linprog([-float(p[0]) for p in pay],A_ub=[[-float(p[1]) for p in pay]],
                b_ub=[0],A_eq=[[1]*len(pay)],b_eq=[1])
    assert fit.success and abs(-fit.fun-float(F(23,6)))<1e-9
    known=result(human,None,0,precalibrated=True)[1]
    output=dict(worlds=worlds,public_initial_inventory=inventory,query=chosen,enumerated=len(records),
                distinct_best_rules=sorted({r[-1] for r in bests}),human=list(map(str,score)),
                matched_external=list(map(str,result(extern,chosen,0)[1])),
                unbound_recipient=str(result(human,chosen,0,True)[1][1]),
                best_deterministic=str(best),randomized_supremum='23/6',lp_closure=-fit.fun,
                calibrated_copy=list(map(str,known)),worldwise_human=ref)
    Path('results.json').write_text(json.dumps(output,indent=2))
    print(output)

if __name__=='__main__':main()
