"""Sharp finite-table identification and decision audit of HRI 2024 section 4.6.2."""
from fractions import Fraction as F
from itertools import product
import json

# Initial performance strata. Four second-stage trials per participant.
sizes=(64,36,20)
hits=(61,16,10)
names=('easier','baseline','harder')
observed=sum(hits)
missing=[(i,j) for i in range(3) for j in range(3) if i!=j]
fixed_ranges=[[] for _ in names]
gap=[]
for vertex in product((0,1),repeat=6):
    table=[[hits[i] if j==i else 0 for j in range(3)] for i in range(3)]
    for (i,j),bit in zip(missing,vertex):table[i][j]=bit*sizes[i]
    columns=list(map(sum,zip(*table)))
    for values,v in zip(fixed_ranges,columns):values.append(observed-v)
    gap.append(observed-max(columns))

def worst_regret(row,weights):
    # Include fractional routing as independent preassignment probabilities.
    p=F(hits[row],sizes[row])
    return max(max(u)-sum(x*y for x,y in zip(weights,u))
               for a,b in product((0,1),repeat=2) for u in [(p,a,b)])

rows=[]
for i,n in enumerate(sizes):
    p=F(hits[i],n)
    # By symmetry, average any candidate rule with the exchange of unobserved arms.
    # Upper envelope of three affine functions after symmetrization: solve at
    # every feasible crossing and endpoint independently of the closed form.
    lines=[(p,-p),(F(1,2),F(1,2)-p),(F(0),1-p)]
    candidates={F(0),F(1)}
    for a,b in lines:
        for c,d in lines:
            if b!=d and 0<=(k:=(c-a)/(b-d))<=1:candidates.add(k)
    opt=min(worst_regret(i,(k,(1-k)/2,(1-k)/2)) for k in candidates)
    policy=F(int(p>=F(1,2)))
    assert worst_regret(i,(policy,(1-policy)/2,(1-policy)/2))==opt==min(1-p,F(1,2))
    # If an oracle revealed one missing finite count, one unknown arm remains.
    # Enumerate every possible discovered count, not just the vertices.
    post=max(m*(1-m) for count in range(n+1) for m in [max(p,F(count,n))])
    rows.append(dict(stratum=names[i],known_probability=str(p),known_arm_weight=str(policy),
                     worst_regret_count=str(n*opt),after_one_exact_cell=str(n*post),
                     guaranteed_reduction=str(n*(opt-post))))
# Check that an interior table can never beat the largest possible advantage:
# at least the largest observed cell must occur in its own uniform-regime total.
assert max(gap)==observed-max(hits)
print(json.dumps(dict(people=30,trials=sum(sizes),adaptive_count=observed,
    gap_vs_fixed={name:[min(values),max(values)] for name,values in zip(names,fixed_ranges)},
    gap_vs_best_fixed=[min(gap),max(gap)],strata=rows),indent=2))
