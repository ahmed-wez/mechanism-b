"""Research chosen before and after a demand for reimbursement can be made."""
from functools import lru_cache
from fractions import Fraction as F
from commissioning import W,ops,costs
import json

def solve(prize,aligned=False):
    @lru_cache(None)
    def dp(state,opened,petitioned):
        k=len({w[0] for w in state});orientation=len({w[1] for w in state})
        local,remote=costs(state)
        # Tuple: total physical cost, founder cost net of grants, grant, lab, and outsider cost.
        pay=prize if petitioned and k==1 else 0
        best=(12*(local+remote),12*local-pay,F(pay),F(0),12*remote)
        key=lambda v:(v[0],v[1]) if aligned else (v[1],v[0])
        for op,c,new_open,yes in ops(state,opened):
            if not yes or yes==state:continue
            no=tuple(w for w in state if w not in yes)
            branches=[(len(s),dp(s,new_open,petitioned)) for s in (yes,no)]
            cand=tuple(sum(p*r[i] for p,r in branches)/len(state)+(c if i in (0,1,3) else 0) for i in range(5))
            if key(cand)<key(best):best=cand
        if not aligned and not petitioned and orientation==1 and k>1 and 12*(remote-F(5,4))>prize:
            # Credible continuation: clearinghouse can refuse. Cash will stop when
            # the local calibration is complete. Only verified completion is paid.
            cand=dp(state,opened,True)
            if key(cand)<key(best):best=cand
        return best
    return dp(W,False,False)
def run():
    rows=[]
    for b in (F(0),F(2),F(5,2)):
        rows.append(dict(prize=str(b),cash=list(map(str,solve(b))),human=list(map(str,solve(b,True)))))
    return rows
if __name__=='__main__':print(json.dumps(run(),indent=2))
