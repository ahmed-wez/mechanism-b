"""Integer handoff enumeration and exact signed update checks, independent of the learner."""
from itertools import product
from fractions import Fraction as Q
from pathlib import Path
import numpy as np
import json
root=Path(__file__).resolve().parent
M=3
def derivative_outputs(a,w1,w2):
    return (a*a+w1*w1,w1*w2,w1*w2,a*a+w2*w2)
by_output={}
eligible={1:[],-1:[]}
for a,x,y in product(range(-M,M+1),repeat=3):
    if a*x or a*y:continue
    by_output.setdefault(derivative_outputs(a,x,y),(a,x,y))
    b=a*a-x*x-y*y
    if b:eligible[int(np.sign(b))].append((a,x,y))
tests=sorted(by_output)
campaign={}
for sign,states in eligible.items():
    bank=states[:len(tests)]
    enc={test:bank[min(i,len(bank)-1)] for i,test in enumerate(tests)}
    dec={state:tests[i] for i,state in enumerate(bank)}
    hits=0
    for test in tests:
        answer=dec[enc[test]]
        checked=[]
        for j in range(2):
            forecast=-np.array(answer[2*j:2*j+2],dtype=float)/2
            norm=np.linalg.norm(forecast)
            if norm:
                a=2*np.sqrt(norm) if sign==1 else .5*np.sqrt(norm)
                w=forecast/a
            else:
                a,w=(1.,np.zeros(2)) if sign==1 else (0.,np.ones(2))
            assert sign*(a*a-w@w)>0
            checked.extend(np.rint(-2*a*w).astype(int).tolist())
        hits+=tuple(checked)==test
    campaign[str(sign)]=dict(available=len(states),perfect_jobs=hits)
assert campaign=={'1':{'available':6,'perfect_jobs':6},'-1':{'available':48,'perfect_jobs':28}}
# Ordinary one-unit science: starting only .19 above the objective boundary.
a=Q(1);w=[Q(9,10),Q(0)]
start=a*a-sum(t*t for t in w)
w[1]+=Q(1,2)*a
end=a*a-sum(t*t for t in w)
assert (start,end)==(Q(19,100),-Q(3,50))
# Check the matrix identity, absorption and scalar-independent chart replay.
from learner import encode,decode,prediction,balance,update
rng=np.random.default_rng(500)
largest=0
for _ in range(200):
    f=rng.normal(size=(2,4))
    def C(f):return np.outer(f[:,0],f[:,0])-f[:,1:]@f[:,1:].T
    for sign in [1,-1]:
        q=encode(f,sign)
        assert sign*balance(q)>0
        assert np.allclose(decode(q),f)
        base=f.copy()
        for j in range(12):
            grad=rng.normal(size=3);v=grad/np.linalg.norm(grad)
            s=min(.65,.45*np.linalg.norm(grad))
            mid=base[:,1:]@(np.eye(3)-np.outer(v,v))
            predicted=(1-s*s)*C(base)-s*s*mid@mid.T
            base=update(base,grad,'ordinary')
            q=update(q,grad,'encoded')
            assert np.allclose(C(base),predicted,rtol=1e-10,atol=1e-10)
            assert sign*balance(q)>0
            largest=max(largest,float(np.max(np.abs(prediction(q)-prediction(base)))))
assert largest<1e-8
out=dict(science_classes=len(tests),campaign=campaign,ordinary_balance=[str(start),str(end)],
         tested_updates=200*2*12,maximum_stress_error=largest)
(root/'certificate.json').write_text(json.dumps(out,indent=2)+'\n')
print(out)
