"""Exact pure equilibrium regions for a binding lottery over final authority."""
import json
from pathlib import Path
from fractions import Fraction as F
from authority import G,value

def narrow(interval,a,b):
    lo,hi=interval
    # Require (1-z)*a+z*b >= 0 over z in [0,1].
    if a==b:
        return (lo,hi) if a>=0 else (1,0)
    root=a/(a-b)
    return (max(lo,root),hi) if b>a else (lo,min(hi,root))

def regions(B,A):
    intervals=[]
    for i,x in enumerate(G):
        for j,y in enumerate(G):
            lim=(F(0),F(1))
            for own,other,k,c,flip in [(x,y,i,B,False),(y,x,j,A,True)]:
                # Strict discrete concavity in own effort permits nearest-neighbor comparisons.
                for h in [k-1,k+1]:
                    if h not in range(len(G)):continue
                    gaps=[value(c,own,other,t)-value(c,G[h],other,t) for t in [flip,not flip]]
                    lim=narrow(lim,*gaps)
                    if lim[1]<lim[0]:break
                if lim[1]<lim[0]:break
            if lim[0]<=lim[1]:
                line=[value(B,x,y,t) for t in (False,True)]
                intervals.append((lim,line,x,y))
    return intervals

def main():
    out={}
    for name,B,A in [('PLOW',20,35),('LOW',20,20),('HIGH',35,35),('PHIGH',35,20)]:
        r=regions(B,A)
        ends=sorted(set(z for (lo,hi),_,_,_ in r for z in (lo,hi)))
        # One-sided suprema handle changes in the worst equilibrium at ties.
        best=(-100,None);robust=(-100,None)
        def test(z,active):
            nonlocal best,robust
            vals=[(1-z)*p[0]+z*p[1] for _,p,_,_ in active]
            if max(vals)>best[0]: best=(max(vals),z)
            if min(vals)>robust[0]: robust=(min(vals),z)
        for lo,hi in zip(ends,ends[1:]):
            interior=[v for v in r if v[0][0]<hi and v[0][1]>lo]
            assert interior
            # Every founder payoff line is nonincreasing in z at fixed efforts.
            test(lo,interior)
        for z in ends:
            test(z,[v for v in r if v[0][0]<=z<=v[0][1]])
        # Independently enumerate all 21 unilateral deviations on interior test points.
        for z in [F(1,10), F(1,2), F(9,10)]:
            def blend(c,x,y,d):
                return (1-z)*value(c,x,y,d)+z*value(c,x,y,not d)
            pay={(x,y):(blend(B,x,y,False),blend(A,y,x,True)) for x in G for y in G}
            direct={(x,y) for (x,y),(p,a) in pay.items()
                    if p==max(pay[h,y][0] for h in G) and a==max(pay[x,h][1] for h in G)}
            assert direct=={(x,y) for (l,h),_,x,y in r if l<=z<=h}
        out[name]=dict(favorable_supremum=float(best[0]),at_or_limit=str(best[1]),
                       worst_pure_eq_supremum=float(robust[0]),at_or_right_limit=str(robust[1]))
    Path('shared_results.json').write_text(json.dumps(out,indent=2))
    print(out)
if __name__=='__main__':main()
