"""Compile asymmetric proper-score tests, invert them, and bound the private alternative."""
from fractions import Fraction as F
from itertools import product
import json
from study import HERE,states,mass,p,weight

low=sorted({min(q,1-q) for q in p})
w={min(q,1-q):v for q,v in zip(p,weight)}
observations=[]
for col in (0,1):
    posterior={}
    for j in range(3):
        pairs=[m for x,m in zip(states,mass) if x[col]==j]
        t=sum((m[1] for m in pairs),F(0));n=sum(map(sum,pairs))
        posterior[j]=t/n
    # Stop-loss transform E[(P-k)+]. Score paid on a revealed individual label.
    def evaluate(k):
        return sum(m[1]*(1-k)-m[0]*k for x,m in zip(states,mass) if posterior[x[col]]>k)
    levels=sorted([1-c for c in low],reverse=True)
    # Recover highest first from strike at the next level, then use prevalence for the last.
    recovered={}
    for top,strike in zip(levels,levels[1:]):
        residual=evaluate(strike)-sum(v*(q-strike) for q,v in recovered.items())
        recovered[top]=residual/(top-strike)
    last=levels[-1]
    left=F(1,2)-sum(c*w[c] for c in low)-sum((2*q-1)*v for q,v in recovered.items())
    recovered[last]=left/(2*last-1)
    exact={q:sum(sum(m) for x,m in zip(states,mass) if posterior[x[col]]==q) for q in levels}
    assert recovered==exact
    for x,m in zip(states,mass):
        first=sum(sum(v) for other,v in zip(states,mass) if other[col]==x[col])
        assert first*(sum(m)/first)==sum(m)
    observations.append(dict(probes=[str(x) for x in levels[1:]],masses={str(k):str(v) for k,v in recovered.items()},
                             protective_score=str(4*evaluate(F(3,4)))))
# Linear optimization on the class of ALL calibrated forecasts with these symmetric scores.
vertices=[]
rhs=F(1,2)-sum(c*w[c] for c in low)
for free in range(3):
    others=[i for i in range(3) if i!=free]
    for pattern in product((0,1),repeat=2):
        vec=[F(0)]*3
        for i,b in zip(others,pattern):vec[i]=b*w[low[i]]
        vec[free]=(rhs-sum((1-2*c)*v for c,v in zip(low,vec)))/(1-2*low[free])
        if 0<=vec[free]<=w[low[free]]:
            private=sum(v*(1-c-c/4) for c,v in zip(low,vec) if 1-c>F(3,4))
            vertices.append(private)
assert max(vertices)==F(21,100)
out=dict(audits=observations,private_upper=str(max(vertices)),vertices=list(map(str,vertices)))
(HERE/'audit.json').write_text(json.dumps(out,indent=2))
print(out)
