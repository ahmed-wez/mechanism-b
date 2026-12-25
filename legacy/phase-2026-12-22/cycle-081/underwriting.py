"""A cash-limited sponsor can choose the unsubsidized menu and then finish the study."""
from fractions import Fraction as F
from itertools import combinations,product
import json
V=(F(0),F(4),F(6))
C=(F(0),F(1),F(5,3))
Q=F(3,4)
# LP variables (probability of one test, probability of full research, rich price).
def dot(a,x):return sum(v*w for v,w in zip(a,x))
def solve3(rows):
    mat=[list(map(F,a)) + [F(b)] for a,b in rows]
    for i in range(3):
        j=next((j for j in range(i,3) if mat[j][i]),None)
        if j is None:return None
        mat[i],mat[j]=mat[j],mat[i]
        mat[i]=[v/mat[i][i] for v in mat[i]]
        for j in range(3):
            if j!=i:
                scale=mat[j][i];mat[j]=[b-scale*a for a,b in zip(mat[i],mat[j])]
    return tuple(r[-1] for r in mat)
def optimum(direct,pooled=True):
    constraints=[((-1,0,0),0),((0,-1,0),0),((1,1,0),1),((0,0,-1),0),
                 ((0,0,1),2),((4,6,1),6),
                 (((1-Q), (1-Q)*C[2], -Q),-Q*C[2])]
    # Rich can take the free plan; the remaining required reads are respectively
    # 5/3, 2/3 and 0. If direct work is dear, the client can also selectively
    # finish a branch or stop there. Outside utility is the larger at each leaf.
    if direct is not None:
        d=F(direct)
        value2=max(F(3),F(6)-d) # after miss: already eliminated one phase
        after_self_paid_miss=value2 if 2*d<=2 else F(3)
        value1=max(F(0),(F(6)+2*after_self_paid_miss)/3-d)
        after=(F(6)+2*value2)/3
        constraints.append(((after-value1,6-value1,1),6-value1))
        if pooled:
            # A competing lab can quote one price before the free-plan lottery
            # and cover every remaining branch from its own working balance.
            constraints.append(((d,d*C[2],1),d*C[2]))
    vertices=[v for eq in combinations(constraints,3) if (v:=solve3(eq)) is not None
              and all(dot(a,v)<=b for a,b in constraints)]
    if not vertices:return None
    v=max(vertices,key=lambda p:(4*p[0]+6*p[1],-p[2]))
    return dict(one=v[0],full=v[1],payment=v[2],poor_benefit=4*v[0]+6*v[1],
                poor_cost=v[0]+C[2]*v[1],funding_margin=Q*(v[2]-C[2])-(1-Q)*(v[0]+C[2]*v[1]))
def run():
    # Exhaustive verification that a known local orientation permits one signed
    # query per tested phase. No need for the donor's own site to share orientation.
    by=[]
    for f,g in product(range(3),range(2)):
        steps=0
        for phase in (0,1):
            steps+=1
            signed=1^int((1-g)!=g and phase==f)
            if not signed:detected=phase;break
        else:detected=2
        assert detected==f;by.append(steps)
    assert F(sum(by),len(by))==C[2]
    return dict(states=6,results=[dict(outside_unit_cost=str(d),self_funded=optimum(d,False),competing_lab=optimum(d,True))
                                 for d in (None,F(2),F(3,2),F(1))])
if __name__=='__main__':print(json.dumps(run(),indent=2,default=str))
