"""Finite-horizon Bellman backup over observation histories, built from physical boards."""
from functools import lru_cache
from pathlib import Path
import json
root=Path(__file__).resolve().parent
cases=json.loads((root/'policies.json').read_text())
errors=harm=approved=0
for row in cases:
    states=(row['residue'],row['residue']+3)
    bits=list(map(int,row['bits']))
    def go(s,op):
        return (s+1+3*(op=='b')*bits[s])%6
    for j,initial in enumerate(states):
        s=initial
        for op in row['current0'][1]+row['current0'][2+j]:
            if op!='?':
                s=go(s,op)
        errors+=(s%2)!=(initial%2)
        approved+=s%2==0
        harm+=s%2==0 and initial%2==1
    for criterion in ('current','origin','restore'):
        for penalty in (0,1):
            claimed=row[criterion+str(penalty)][0]
            # "worlds" keeps the initial labels through physical state mergers.
            @lru_cache(None)
            def value(worlds,remaining):
                if criterion=='current' and len({s for i,s in worlds})==1:
                    return 0
                if len(worlds)==1 and (criterion!='restore' or worlds[0][0]==worlds[0][1]):
                    return 0
                if remaining<len(worlds):
                    return 10000
                vals=[]
                for op in 'ab':
                    dest=tuple((i,go(s,op)) for i,s in worlds)
                    charge=sum(1+penalty*(s%2) for _,s in dest)
                    if charge<=remaining:
                        vals.append(charge+value(dest,remaining-charge))
                parts=[tuple(w for w in worlds if (w[1]==row['marker'])==b) for b in (False,True)]
                if all(parts):
                    vals.append(len(worlds)+sum(value(part,remaining-len(worlds)) for part in parts))
                return min(vals,default=10000)
            assert value(tuple(zip(states,states)),claimed)==claimed
result=dict(verified_optima=len(cases)*6,deployments=len(cases)*2,misclassified=errors,
            stale_approvals=approved,stale_adverse_approvals=harm)
(root/'verification.json').write_text(json.dumps(result,indent=2)+'\n')
print(result)
