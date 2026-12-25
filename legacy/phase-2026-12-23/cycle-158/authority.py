"""Enumerate scientific search and control choices on the published effort grid."""
import json
from fractions import Fraction as F
from pathlib import Path
G=tuple(F(i,20) for i in range(21))

def value(B,x,y,delegate):
    # Independent discovery draws, conditional on the two investigators' choices.
    both=x*y
    return (10*(1-x)*(1-y)+40*x*(1-y)+B*(1-x)*y+
            (B if delegate else 40)*both-25*x*x)

def response(B,y,d):
    return max(value(B,x,y,d) for x in G)

def main():
    results={}
    for B in (20,35):
        k=[response(B,y,False) for y in G]
        d=[response(B,y,True) for y in G]
        for i,y in enumerate(G):
            for x in G:
                assert value(B,x,y,False)-value(B,x,y,True)==(40-B)*x*y
            assert d[i]<=k[i]
        threshold=[]
        for keep in k:
            threshold.append(next((float(y) for y,z in zip(G,d) if z>keep),None))
        # A second founder-funded search receives exactly the same scientific technology.
        direct=max((10+30*(1-(1-x)*(1-y))-25*(x*x+y*y),x,y) for x in G for y in G)
        results[B]=dict(retain=list(map(float,k)),delegate=list(map(float,d)),
                        min_delegate_rate_for_strict_gain=threshold,
                        direct_two_funded=[float(q) for q in direct])
    # Cross-check with the authors' Table 2 equilibrium efforts (keep x,y and delegate x,y).
    treatments={'PLOW':(20,35,55,25,35,45),'LOW':(20,20,55,25,25,55),
                'HIGH':(35,35,45,35,35,45),'PHIGH':(35,20,45,35,25,55)}
    report={}
    for name,(B,A,x,y,u,v) in treatments.items():
        x,y,u,v=[F(i,100) for i in (x,y,u,v)]
        # Swapping agent and principal swaps the meaning of who delegates.
        assert value(B,x,y,False)==response(B,y,False) and value(A,y,x,True)==response(A,x,True)
        assert value(B,u,v,True)==response(B,v,True) and value(A,v,u,False)==response(A,u,False)
        keep=response(B,y,False);give=response(B,v,True)
        # Split the change at the original subordinate's search success probability.
        at_original=response(B,y,True)
        report[name]=dict(keep=float(keep),give=float(give),same_search_authority_effect=float(at_original-keep),
                          induced_search_effect=float(give-at_original),net=float(give-keep))
    Path('results.json').write_text(json.dumps(dict(frontiers=results,equilibrium=report),indent=2))
    for B,r in results.items():
        print(B,r['min_delegate_rate_for_strict_gain'],r['direct_two_funded'],min(r['delegate']),max(r['delegate']))
    print(report)
if __name__=='__main__': main()
