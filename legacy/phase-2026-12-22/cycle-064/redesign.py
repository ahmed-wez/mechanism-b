"""Named delivery bonus; classify only from recorded transactions and count its cost."""
from fractions import Fraction as F
from itertools import product
import json
from market import v,dup,w,s,k
from founder import states,probs,late,P

u=F(9,8)
def allocate(st,outside,bonus):
    # Two original slots. Freely allocate both, including a second current
    # unit, an external current sale, and any remaining compatible buyer work.
    jobs=('cur0','cur1','other_current','orig0','orig1','outside')
    choices=[]
    for pair in product(jobs,repeat=2):
        if pair.count('outside')>outside:continue
        if any(pair.count(f'orig{i}')>st[i] for i in range(2)):continue
        utility=3*pair.count('outside')+F(1,2)*pair.count('other_current')
        for i in range(2):
            n=pair.count(f'cur{i}')
            if n:
                utility+=(dup[i] if st[i] else v[i])+(n-1)*dup[i]
            utility+=w[i]*pair.count(f'orig{i}')
        utility+=bonus*int('cur0' in pair)
        choices.append((utility,tuple(sorted(pair))))
    maximum=max(x[0] for x in choices)
    outcomes={y for z,y in choices if z==maximum}
    assert len(outcomes)==1
    return maximum,outcomes.pop()

def simulate(M,c,fee,early,restricted,bonus,delay,booking):
    histories={};cash=miss=0
    for st,p in probs.items():
        remaining=M-early if restricted<2 else 0
        if restricted==1:remaining=min(1,remaining)
        _,trace=allocate(st,remaining,bonus)
        hist=histories.setdefault(trace,[])
        hist.append(st)
        external=trace.count('outside')
        # A directly sold post-comparison job earns the owner's full net
        # margin. It no longer affects the already executed choices.
        late_jobs=(M-early-external) if P>c else 0
        cash+=p*((early+late_jobs)*(P-c)+external*fee-bonus*int('cur0' in trace))
        miss+=p*sum(not st[i] and f'cur{i}' not in trace for i in range(2))
    cash-=F(3,8)*restricted
    for hist in histories.values():
        p=sum(probs[st] for st in hist)
        q=sum(probs[st] for st in hist if not st[0])/p
        stop=late(q,delay)
        if booking is not None:stop=max(stop,12*q-booking)
        cash+=p*stop
    return cash,miss

def main():
    # Check voluntary effort when all choices, swaps and the named bonus
    # are anticipated. In both market regimes private groups can pool returns.
    for M in (0,1,2):
        for bonus in (0,u):
            e={}
            for acts in product((0,1),repeat=2):
                val=-sum(k[i]*acts[i] for i in range(2))
                for st in states:
                    prob=F(1)
                    for i in range(2):
                        rate=s[i]*acts[i]
                        prob*=rate if st[i] else 1-rate
                    val+=prob*(sum(v[i]*st[i] for i in range(2))+allocate(st,M,bonus)[0])
                e[acts]=val
            # Without a high bid a bonus for taking current units can already
            # distort original effort. Do not certify or optimize that menu.
            if M and bonus:assert e[(1,1)]>max(z for a,z in e.items() if a!=(1,1))
    result=[]
    for M,c,d,book in ((1,3,1,None),(2,3,1,None),(1,5,1,None),(1,5,1,F(1)),
                      (1,5,1,F(1,4)),(1,5,0,None)):
        rows=[]
        for early,res,bonus in product(range(M+1),range(3),(F(0),u)):
            if bonus and (early==M or res==2):continue
            cash,miss=simulate(M,c,F(1,2),early,res,bonus,d,book)
            rows.append((cash,miss,early,res,bonus))
        best=max(z[0] for z in rows)
        result.append(dict(M=M,spare_cost=c,delay=d,booking=str(book),
                           best=[list(map(str,z)) for z in rows if z[0]==best]))
    return result
if __name__=='__main__':print(json.dumps(main(),indent=2))
