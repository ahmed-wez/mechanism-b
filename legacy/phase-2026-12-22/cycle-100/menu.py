"""Prepay the value of the operator's option to investigate. Price only the executed cancellation."""
from fractions import Fraction as F
from functools import lru_cache
import json
from commission import N,values,posterior,cs,cost,solve

def technology(x,cap,unit):
    @lru_cache(None)
    def node(n,h):
        m=sum(w*c for w,c in zip(posterior(n,h),cs))
        options=[(F(0),F(0),F(0)),(x-m,F(1),F(0))]
        if n<cap:
            p=m/F(7,8);lo=node(n+1,h);hi=node(n+1,h+1)
            options.append(((1-p)*lo[0]+p*hi[0]-unit,
                            (1-p)*lo[1]+p*hi[1],1+(1-p)*lo[2]+p*hi[2]))
        return max(options,key=lambda a:a[0])
    return node(0,0)

def compare(cap,unit,rebates,entry):
    tech=[technology(x,cap,unit) for x in values]
    menu=[j for j,b in enumerate(rebates) if b>=entry]
    largest_gain=F(0);largest_veto_gain=F(0)
    for i,w in enumerate(values):
        def utility(j,veto=False):
            b=rebates[j]-entry
            if veto: return (1-tech[j][1])*b+tech[j][1]*max(b+w-values[j],0)
            return b+tech[j][1]*(w-values[j])
        truthful=utility(i) if i in menu else F(0)
        largest_gain=max(largest_gain,max([0]+[utility(j) for j in menu])-truthful)
        largest_veto_gain=max(largest_veto_gain,max([0]+[utility(j,True) for j in menu])-truthful)
    return dict(max_reporting_gain=str(largest_gain),veto_gain_even_if_rebate_forfeit_on_veto=str(largest_veto_gain),
                worst_owner_margin=str(min(tech[j][0]-rebates[j]+entry for j in menu)))

def run():
    cap=6
    tech=[technology(x,cap,cost) for x in values]
    rebates=[r[0] for r in tech]
    fixed=[max(F(0),x-F(7,16)) for x in values]
    increments=[r-b for r,b in zip(rebates,fixed)]
    entry=F(1,1000)
    feasible=[i for i,b in enumerate(rebates) if b>=entry]
    assert all(tech[i][1:]==(solve(x,'complete')[3],solve(x,'complete')[2]) for i,x in enumerate(values))
    assert all(rebates[i]+(w-x)*tech[i][1]<=rebates[k] for k,w in enumerate(values) for i,x in enumerate(values))
    return dict(menu=[dict(value=str(x),rebate=str(r),cancel=str(q),reads=str(a),increment_over_fixed=str(g))
                      for x,(r,q,a),g in zip(values,tech,increments)],
                entry=str(entry),eligible=feasible,max_working_reserve=str(max(rebates)-entry+cap*cost),
                matched=compare(cap,cost,rebates,entry),obsolete_cap_one=compare(1,cost,rebates,entry),
                upgraded_cap_twelve=compare(12,cost,rebates,entry))
if __name__=='__main__':print(json.dumps(run(),indent=2))
