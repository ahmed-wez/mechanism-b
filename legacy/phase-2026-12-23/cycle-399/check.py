"""Exact primal/dual checks and unrestricted raw-history empirical decoders."""
import json
from itertools import combinations
from fractions import Fraction as F
from frontier import policies,active,rows,late,types
def exact(x):
    return F(x).limit_denominator(100000)
def empirical(k):
    # Allow same truth row to encode differently for different original histories.
    def cost(x,word):
        return sum(late[x,j] for j in range(3) if ((word>>j)&1)!=rows[x][j])
    return min(sum(min(cost(x,z) for z in book) for x in active)
               for book in combinations(range(8),k))
result=json.load(open('results.json'))
verified={}
for label,r in result.items():
    k=int(label)
    policies_here=list(policies(k))
    report={}
    for tag in ['fixed_world','public_tape_late_question']:
        cert=r[tag];value=exact(cert['value'])
        mix=[(exact(w),row) for w,row in cert['certificate']]
        dual=list(map(exact,cert['dual']))
        allowed={tuple(map(int,(p.ravel() if tag=='fixed_world' else p.max(axis=1)))) for p in policies_here}
        assert all(tuple(row) in allowed and w>=0 for w,row in mix)
        assert min(dual)>=0 and sum(dual)==sum(w for w,_ in mix)==1
        assert max(sum(w*row[j] for w,row in mix) for j in range(len(dual)))==value
        scale=1
        from math import lcm
        for w in dual:scale=lcm(scale,w.denominator)
        scaled=[int(w*scale) for w in dual]
        assert min(sum(a*b for a,b in zip(p,scaled)) for p in allowed)==value*scale
        report[tag]=str(value)
    report['raw_empirical']=empirical(k)
    verified[label]=report
print(json.dumps(verified,indent=1))
