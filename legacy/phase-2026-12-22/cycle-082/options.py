"""Compare a public access option, copied histories, and subgame temptations."""
from fractions import Fraction as F
from functools import lru_cache
from exchange import tests,utility,H,late
from motive import policy
E=F(33,32);K=F(1,16);SLOTS=2;M=1
def private_tree(early,holder_n=0,cap=None):
    @lru_cache(None)
    def opt(rows):
        _,s=utility(rows)
        val=(late(rows,SLOTS),s,F(0));best=val;op=None
        def key(z):return z[0]-holder_n*z[1],-z[1]
        for a,x,y,p in tests(rows):
            left=opt(x)[0];right=opt(y)[0]
            c,s,n=[p*u+(1-p)*v for u,v in zip(left,right)]
            v=(early+c,s,1+n)
            if key(v)<key(best):best,op=v,a
        return best,op
    return opt
def run():
    target=policy(SLOTS,M,K,1,False,E)
    base=policy(SLOTS,M,K,0,False,E)(H)[0]
    aligned,root=target(H)
    # Posted, per-recognized-operation payment, funded by founder; live veto remains.
    handling_fee=K+F(1,64)
    buyer=private_tree(E+handling_fee)
    (cost,coverage,n),action=buyer(H)
    # Offer positive signing rent, even against the aligned researcher's offer.
    bonus=max(F(0),aligned[1]-(M*coverage+(handling_fee-K)*n))+F(1,96)
    nodes=[];leaves=[]
    def walk(rows,path,prob):
        v,a=target(rows)
        stop=(late(rows,SLOTS),M*utility(rows)[1])
        joint=private_tree(E+K,M)(rows)[0]
        pair_deviation=(v[0]-v[1])-(joint[0]-M*joint[1])
        if a is None:
            leaves.append((path,prob,len(rows)));return
        nodes.append(dict(history=path,probability=prob,solo_stop_gain=v[0]-stop[0],
                          pair_stop_gain=(v[0]-v[1])-(stop[0]-stop[1]),
                          pair_replan_gain=pair_deviation))
        _,x,y,p=next(t for t in tests(rows) if t[0]==a)
        walk(x,path+'1',prob*p);walk(y,path+'0',prob*(1-p))
    walk(H,'',F(1))
    # After signing, each holder continuation must strictly beat stopping without
    # further research. Signing bonus and earlier payments are already sunk.
    margins=[]
    def audit(rows):
        (c,s,n),q=buyer(rows)
        if q is None:return
        margins.append(M*(s-utility(rows)[1])+(handling_fee-K)*n)
        _,x,y,_=next(t for t in tests(rows) if t[0]==q)
        audit(x);audit(y)
    audit(H)
    assert min(margins)>0 and cost+bonus<aligned[0]
    return dict(cash_unpaid=base,aligned_unpaid=aligned,nominal_gain=base[0]-aligned[0],
                fee=handling_fee,signing_bonus=bonus,optimal_paid_cost=cost+bonus,
                customer_net=M*coverage+(handling_fee-K)*n+bonus,paid_coverage=coverage,
                paid_reads=n,holder_strict_margin=min(margins),aligned_nodes=nodes,
                max_refusal_gain=max(v['solo_stop_gain'] for v in nodes),
                largest_joint_gain=max(v['pair_replan_gain'] for v in nodes))
if __name__=='__main__':
    import json
    print(json.dumps(run(),indent=2,default=str))
