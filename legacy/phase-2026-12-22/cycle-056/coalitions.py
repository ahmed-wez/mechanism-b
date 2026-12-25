"""Exact ex ante unilateral and transferable-utility coalition tests."""
from fractions import Fraction as F
import json

N = 20
counts = range(N + 1)
cost = F(3, 32)
blank = [F(15, 16)**N * F(4, 5)**k for k in counts]
information = [11 * (blank[0] - p) for p in blank]
harm = [F(9, 32)*k - (blank[0] - p)/2 for k, p in enumerate(blank)]

def gain(m, k):
    return F(m, N)*information[k] - cost*k

def primary(k):
    dist = [F(1)]
    for i in range(N):
        p = F(1, 2) if i < k else F(7, 8)
        after = [F(0)]*(len(dist)+1)
        for y, prob in enumerate(dist):
            after[y] += prob*(1-p)
            after[y+1] += prob*p
        dist = after
    assert sum(dist) == 1
    return dist

dist = [primary(k) for k in counts]
best = max(counts, key=lambda k: gain(N, k))
team = gain(N, best)
local = gain(N, 1)
sizes = {m: max(gain(m, k) for k in range(m+1)) for m in counts}
# A bounded statistic cannot move its expectation by more than range times TV.
tv = [sum(max(F(0), a-b) for a,b in zip(dist[0], row)) for row in dist]
lower = max(gain(N,k)/tv[k] for k in counts if k)
for t in range(1,N+1):
    tail = [sum(row[t:]) for row in dist]
    face = max(gain(N,k)/(tail[0]-tail[k]) for k in counts if k)
    if face == lower:
        break
else:
    raise AssertionError("No sharp one-threshold certificate")

for m in range(1, N+1):
    for k in range(1,m+1):
        assert F(m,N)*team >= gain(m,k)
        assert F(m,N)*face*(tail[0]-tail[k]) >= gain(m,k)
        assert k*local >= gain(m,k)
price = max(gain(N,k)/harm[k] for k in counts if k)
assert price == gain(N,1)/harm[1]
joint = max(counts, key=lambda k: gain(N,k)-harm[k])
# Least expected payment, allowing large reserves. Each receipt-count cell
# has a likelihood ratio. The best reduction per expected dollar bounds
# every nonnegative payment schedule, including nonmonotone schedules.
rare = [row[-1] for row in dist]
rare_face = max(gain(N,k)/(rare[0]-rare[k]) for k in counts if k)
for k in counts:
    assert min(b/a for a,b in zip(dist[0],dist[k])) == rare[k]/rare[0]
assert all(rare_face*(rare[0]-rare[k])*F(m,N) >= gain(m,k)
           for m in range(1,N+1) for k in range(1,m+1))
# Participation at lambda=1 limits the expected payout. Subtract that
# constraint times the marginal incentive per expected dollar in cell 18.
delta = [a-b for a,b in zip(dist[0],dist[1])]
ratio = delta[18]/dist[0][18]
adjusted = [d-ratio*a for d,a in zip(delta,dist[0])]
assert ratio > 0 and {i for i in counts if adjusted[i]>0} == {19,20}
cap = (gain(N,1)-ratio*harm[best])/sum(max(F(0),x) for x in adjusted)
partial = (harm[best]-cap*sum(dist[0][19:]))/dist[0][18]
award = [F(0)]*18+[partial,cap,cap]
assert 0 < partial < cap
for m in range(1,N+1):
    for k in range(1,m+1):
        assert F(m,N)*sum(v*(a-b) for v,a,b in zip(award,dist[0],dist[k])) >= gain(m,k)
print(json.dumps(dict(first_profitable_size=next(m for m in counts if sizes[m]>0),
    first_four_surplus=float(sizes[4]), best_omissions=best,
    team=float(team), local_total=float(N*local), sponsor_entry=float(team/harm[best]),
    losses_averted=float(harm[best]), sponsor_renegotiation=float(price),
    renegotiated_at_unit_value=joint, joint_surplus=float(gain(N,joint)-harm[joint]),
    participating_minimum_face=float(cap), payment_at_18=float(partial), least_expected=float(rare_face*rare[0]), rare_reserve=float(rare_face), count_threshold=t, minimum_face=float(face), expected_payment=float(face*tail[0]),
    binding=[k for k in counts if k and face*(tail[0]-tail[k])==gain(N,k)],
    actual_receipt_probability=float(tail[0]), size_count_pairs=sum(range(1,N+1))),indent=2))
