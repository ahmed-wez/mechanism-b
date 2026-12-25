"""A common commissioning purpose, costly fallible reading, and optional receipt inspection."""
import json
import sys
from fractions import Fraction as F
from itertools import product
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent.parent/'cycle-095'))
from transfer import make

ERROR=F(1,8)
READ_COST=F(1,4)

def evaluated_choices(groups,stakes):
    possible=list(product((0,1),repeat=len(groups)))
    def payoff(state, choices):
        receipts=sum(job[choice] for group,choice in zip(groups,choices) for job in group)
        penalty=sum(stake for stake,choice in zip(stakes,choices) if choice!=state)
        return receipts-penalty
    def read(choices):
        return sum(((1-ERROR)*payoff(i,choices[i])+ERROR*payoff(i,choices[1-i]))
                   for i in (0,1))/2-READ_COST
    no_read={choice:sum(payoff(i,choice) for i in (0,1))/2 for choice in possible}
    yes_read={policy:read(policy) for policy in product(possible,repeat=2)}
    honest=((0,)*len(groups),(1,)*len(groups))
    rival=max(v for k,v in yes_read.items() if k!=honest)
    return dict(blind=max(no_read.values()),follow=yes_read[honest],best_other_read=rival,
                best_read=max(yes_read.values()),read_policies=len(yes_read),
                strict=yes_read[honest]>max(max(no_read.values()),rival))

def run():
    obs=make('oxford',range(2021,2026),'rain')
    jobs={k:(v[0],v[2]) for k,v in obs.items() if v[0]!=v[2]}
    a=list(jobs.values())
    plus=[v for v in a if v==(1,0)]
    minus=[v for v in a if v==(0,1)]
    forms={'whole':[a], 'balanced_pair_and_single':[[plus[0],minus[0]],[plus[1]]],
           'separate_directions':[plus,minus], 'separate_rows':[[j] for j in a]}
    def study(groups,total):
        delta=[abs(sum(x-y for x,y in group)) for group in groups]
        gross=sum(delta)
        # Allocate any slack equally over groups. Used only at/above the
        # continuation thresholds, except the infeasible split case below.
        extra=(total*(1-2*ERROR)-gross)/len(delta)
        stakes=[(v+extra)/(1-2*ERROR) for v in delta]
        assert min(stakes)>=0 and sum(stakes)==total
        return evaluated_choices(groups,stakes)
    outcomes={}
    for name,groups in forms.items():
        imbalance=sum(abs(sum(x-y for x,y in group)) for group in groups)
        threshold=(imbalance+2*READ_COST)/(1-2*ERROR)
        at=study(groups,threshold)
        assert at['follow']==at['blind'] and not at['strict']
        assert study(groups,threshold+F(1,100))['strict']
        outcomes[name]=dict(imbalance=imbalance,infimum=str(threshold),
                            at_boundary={k:str(v) for k,v in at.items()})
    for key,groups,z in [('whole_offered',forms['whole'],F(5,2)),('split_entire_bond',forms['separate_rows'],F(4))]:
        outcomes[key]={k:str(v) for k,v in study(groups,z).items()}
    return dict(disagreements=jobs,contracts=outcomes)
if __name__=='__main__': print(json.dumps(run(),indent=2))
