"""Alternative decision recursion including probes of recipes the child cannot encode."""
from functools import lru_cache
from fractions import Fraction as F
from itertools import product
import json
from construction import option
from calibration import LAWS,TEST,distill,aim,PROBES,observed,design

def value(n,permits,vials,base):
    @lru_cache(None)
    def node(available,other,b):
        size=1+available+other # null mode still possible after any negative sequence
        best=max(4*n*base,F(6*n*int(available>0),size))
        if b:
            for count,in_menu in ((available,True),(other,False)):
                if not count:continue
                hit=6*n if in_menu else 4*n*base
                miss=node(available-int(in_menu),other-int(not in_menu),b-1)
                best=max(best,-1+(hit+(size-1)*miss)/F(size))
        return best
    return node(permits,8-permits,vials)

def check():
    checks=0
    for n in (1,4,12):
        for b in range(9):
            for slots in range(1,10):
                best=max(value(n,k,b,base) for base in (0,1)
                         for k in range(9) if 1<=k+base<=slots)
                derived=4*n+max(option(q,n) for q in range(min(8,b,slots-1)+1))
                assert best==derived,(n,b,slots,best,derived)
                checks+=1
    # Ground calibration identity over held-out contexts, separately from the identification solver.
    check_contexts=(-3,-1,3)
    assert len({tuple(aim(g,x) for x in check_contexts) for g in LAWS})==27
    # Independent information lower bound on economic-only experiments by binary tree depth.
    n=len(LAWS);depth=(n-1).bit_length()
    return dict(complete_terminal_menu_comparisons=checks,
                unrestricted_binary_path_lower_bound=n*(depth+1)-2**depth,
                checks_of_full_actor_distillation=sum(distill(g)==g for g in LAWS))
if __name__=='__main__':print(json.dumps(check(),indent=2))
