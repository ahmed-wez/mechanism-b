"""A staged job can request local permissions without submitting worker names."""
from itertools import combinations,product
from pathlib import Path
from fractions import Fraction as F
import json
root=Path(__file__).resolve().parent

def stage(node,targets,permissions):
    start,end=node
    if not any(start<=i<end for i in targets):
        return (0,0) # dormant mechanical branch; no inquiry leaves it
    if end-start==1:
        return (1,int(permissions[start]))
    mid=(start+end)//2
    left=stage((start,mid),targets,permissions)
    right=stage((mid,end),targets,permissions)
    return tuple(a+b for a,b in zip(left,right))

def run():
    tested=accepted=0
    for k in (0,1,2,3):
        for sites in combinations(range(8),k):
            for choices in product((False,True),repeat=k):
                launched,returned=stage((0,8),sites,dict(zip(sites,choices)))
                assert launched==k and (launched==returned)==all(choices)
                accepted+=launched==returned;tested+=1
    # Stress: production also reaches site 7, which the staged job never touched.
    permits={2:True,7:False}
    staged=stage((0,8),[2],permits)
    production=stage((0,8),[2,7],permits)
    missed=(production[0]-production[1]) if staged[0]==staged[1] else 0
    assert missed==1
    return dict(authorization_profiles=tested,released=accepted,
                max_common_line_unauthorized=0,production_only_branch_missed=missed,
                limiting_net_if_two_independent_receivers=str(F(9,16)*F(1,24)-F(3,256)))
if __name__=='__main__':
    d=run()
    (root/'returns.json').write_text(json.dumps(d,indent=2)+'\n')
    print(d)
