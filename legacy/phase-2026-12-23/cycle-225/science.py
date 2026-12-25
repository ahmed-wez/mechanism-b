"""Exact attainable coverage before a future scientific question is revealed."""
from fractions import Fraction as F
from itertools import combinations,product
from pathlib import Path
import json
P=Path(__file__).resolve().parent
def coverage(plan,s,b,adaptive):
    states={(False,False):F(1)};used=F(0)
    for preferred in plan:
        nxt={}
        for (x,h),mass in states.items():
            if h:
                nxt[x,h]=nxt.get((x,h),0)+mass
                continue
            used+=mass
            arm='B' if adaptive and x else preferred
            p=s if arm=='N' else b
            for key,w in [((x,h),1-p),((True,arm=='B'),p)]:
                nxt[key]=nxt.get(key,0)+mass*w
        states=nxt
    return (sum(v for (x,h),v in states.items() if x),sum(v for (x,h),v in states.items() if h),used)
def solve(plans,s,b,adaptive):
    opt=(1-(1-s)**3,1-(1-b)**3)
    points={a:coverage(a,s,b,adaptive) for a in plans}
    regrets={a:(opt[0]-v[0],opt[1]-v[1]) for a,v in points.items()}
    candidates=[(max(v),a,a,F(1)) for a,v in regrets.items()]
    for a,c in combinations(plans,2):
        u,v=regrets[a],regrets[c]
        d,e=u[0]-u[1],v[0]-v[1]
        if d*e<0:
            t=e/(e-d)
            candidates.append((t*u[0]+(1-t)*v[0],a,c,t))
    val,a,c,t=min(candidates)
    return dict(worst_regret=val,plan=[a,c,t],results=[t*x+(1-t)*y for x,y in zip(points[a],points[c])])
def main():
    plans=[''.join(x) for x in product('NB',repeat=3)]
    out={}
    for name,s,b in [('FB',F(21,80),F(15,91)),('IG_first',F(8,12),F(4,12))]:
        out[name]={k:solve(menu,s,b,adapt) for k,menu,adapt in [('fixed_scope',['BBB','NNN'],False),('fixed_schedule',plans,False),('adaptive',plans,True)]}
        if name=='FB':recipe=out[name]['adaptive']['plan']
        a,c,t=recipe
        out[name]['transfer']=[t*x+(1-t)*y for x,y in zip(coverage(a,s,b,True),coverage(c,s,b,True))]
    (P/'results.json').write_text(json.dumps(out,default=str,indent=2)+'\n')
    for name,result in out.items():
        for k,v in result.items():
            if k!='transfer':print(name,k,float(v['worst_regret']),v['plan'],[round(float(x),4) for x in v['results']])
            else:print(name,k,[float(x) for x in v])
if __name__=='__main__':main()
