"""Value an unconditional science delivery and a separately chosen approval."""
from collections import Counter
from fractions import Fraction as F
import json
from pathlib import Path
root=Path(__file__).resolve().parent
cases=json.loads((root/'policies.json').read_text())
out={}
for who in ['protective','private','external','hybrid']:
    sums=Counter()
    for row in cases:
        current=F(row['current0'][0],2)
        origin=F(row['origin0'][0],2)
        # Science pays both parties 5 regardless of how the current state became known.
        # Founder's terminal approval pays 4 on either initial phase.
        # Protective approval pays 4 on even and -6 on odd initial phases.
        # An identified origin can always be used to answer the current-state query.
        # At equality select the informative solution if it is no more costly.
        routes=[(origin,True)]
        if current<origin:
            routes.append((current,False))
        candidates=[(0,0,0,0,0,0)]
        for cost,knows in routes:
            if who in ('protective','external'):
                approvals=F(1,2) if knows else F(0)
                adverse=0
            else:
                approvals=1
                adverse=F(1,2)
            founder=5+4*approvals-cost
            beneficiary=5+4*approvals-10*adverse-cost
            candidates.append((beneficiary if who in ('protective','external') else founder,
                               founder,beneficiary,adverse,cost,int(knows)))
        _,f,h,a,c,k=max(candidates)
        sums.update(dict(founder=f,beneficiary=h,adverse=a,operations=c,origin_retained=k))
    out[who]={k:str(F(v,len(cases))) for k,v in sums.items()}
(root/'selection.json').write_text(json.dumps(out,indent=2)+'\n')
print(out)
