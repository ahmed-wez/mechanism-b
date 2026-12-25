"""Compare a real 19-person operating window with a 20-person window."""
from fractions import Fraction as F
import json
from priority import p,backup,cap,total

def research(H,observation_cost=F(0)):
    deltas=[total(20,d)-total(19,d)-backup for d in (False,True)]
    mean=sum(deltas)/2
    informed=sum(max(0,d) for d in deltas)/2
    V=F(0); first=None; choices=[]
    for h in range(1,H+1):
        admit=mean+V
        learn=-observation_cost+(1-p)*V+p*(h-1)*informed
        first='observe 19' if learn>admit else 'admit 20'
        choices.append(first)
        V=max(admit,learn)
    return dict(horizon=H,cost=str(observation_cost),first=first,
                first_strict_trial_horizon=next((i+1 for i,a in enumerate(choices)
                                                  if a=='observe 19'),None),
                advantage_vs_always_admit=float(V-H*mean),
                perfect_information_advantage=float(H*(informed-mean)))

def displaced(dependent,failed,rank):
    # Remove the twentieth applicant, preserving everyone else's relative rank.
    order=list(range(19))
    order.insert(rank,19)
    baseline=set(order[:cap(20,failed,dependent)])
    actual=set(range(min(19,cap(19,failed,dependent))))
    return baseline-actual

def main():
    # Synthesize a relief dispatch rule using only rank, clearing conditions
    # and the number actually served at 19. No hidden payer type at deployment.
    rule={}
    for dep in (False,True):
        for failed in (False,True):
            for rank in range(20):
                observed=(failed,rank,min(19,cap(19,failed,dep)))
                need=tuple(sorted(displaced(dep,failed,rank)))
                assert observed not in rule or rule[observed]==need
                rule[observed]=need
    from pathlib import Path
    fn=Path(__file__).with_name('dispatch.json')
    fn.write_text(json.dumps({str(k):v for k,v in rule.items()},indent=2)+'\n')
    learned=json.loads(fn.read_text())
    missed_if_named=flex=universal=0
    for dep in (False,True):
        for failed in (False,True):
            for rank in range(20):
                lost=displaced(dep,failed,rank)
                k=(failed,rank,min(19,cap(19,failed,dep)))
                assert set(learned[str(k)])==lost
                missed_if_named+=len(lost-{19})
                flex=max(flex,len(lost))
                universal=max(universal,len(lost|{19}))
    return dict(replays=80,named_only_displaced_others=missed_if_named,flexible_units=flex,
                universal_plus_restoration_units=universal,
                research=[research(h,c) for h in (16,32,33,34,64,128)
                          for c in (F(0),F(1,8))])

if __name__=='__main__':print(json.dumps(main(),indent=2))
