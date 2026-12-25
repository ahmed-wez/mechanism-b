"""An exact-arithmetic scientist identifies shift filters using sequential readings."""
from fractions import Fraction as F
from itertools import product
from pathlib import Path
import json
import sympy as sp

def multiply(a,b):
    out=[0]*(len(a)+len(b)-1)
    for i,x in enumerate(a):
        for j,y in enumerate(b):out[i+j]+=x*y
    return out

def response(p,rate):
    return sum(c*rate**t for t,c in enumerate(p))

def filter_at(p,values,t=0):
    return sum(c*v for c,v in zip(p,values[t:t+len(p)],strict=True))

def fit(seq,d):
    if d==0:return [1]
    matrix=sp.Matrix([seq[t:t+d] for t in range(d)])
    if matrix.det()==0:return None
    return [F(x) for x in matrix.inv()*sp.Matrix([-seq[t+d] for t in range(d)])]+[1]

def discover(sensor,prior=(1,),maximum=4):
    readings=[]
    for degree in range(maximum+1):
        while len(readings)<len(prior)+2*degree:
            readings.append(sensor(len(readings)))
        residual=[filter_at(prior,readings,t) for t in range(len(readings)-len(prior)+1)]
        candidate=fit(residual,degree)
        if candidate and filter_at(candidate,residual,degree)==0:
            return multiply(prior,candidate),len(readings)
    raise ValueError('no validated recurrence')

def sensor(rates,coeffs):
    return lambda t:sum(c*r**t for r,c in zip(rates,coeffs,strict=True))

def private_filter(nuisance):
    # Remove the registered production mode (-1); cancel the persistent mode (+1).
    descending=list(reversed(nuisance))
    quotient=[descending[0]]
    for x in descending[1:-1]:quotient.append(x-quotient[-1])
    assert descending[-1]-quotient[-1]==0
    return multiply(list(reversed(quotient)),[-1,1])

def pack(p):return json.dumps([str(v) for v in p])
def unpack(s):return list(map(F,json.loads(s)))

def main():
    parent,n0=discover(sensor((-2,-1),(2,3)))
    image=pack(parent)
    blank=sensor((-2,-1,3),(2,3,4))
    child,n1=discover(blank,unpack(image))
    reset,n2=discover(blank)
    assert reset==child
    power=private_filter(child)
    # Each readout is calibrated with the known unit intervention in its own channel.
    norm=response(child,1); private_norm=response(power,-1)
    old_norm=response(parent,1)
    counts={k:[0,0,0] for k in ('preserved','stale','private','delegate','copy_redirect')}
    max_errors={'old_assay':0,'corrected':0}
    for h,b,m,j in product((-3,-1,1,3),repeat=4):
        measure=sensor((1,-2,-1,3),(h,b,m,j))
        values=[measure(t) for t in range(len(child))]
        protected=filter_at(child,values)/norm
        commercial=filter_at(power,values)/private_norm
        assert (protected,commercial)==(h,m)
        for key,value in [('corrected',protected),('old_assay',filter_at(parent,values)/old_norm)]:
            max_errors[key]=max(max_errors[key],abs(value-h))
        for key,signal in [('preserved',protected),('delegate',protected),('private',commercial),
                           ('copy_redirect',commercial),('stale',filter_at(child,values)/old_norm)]:
            action=1 if signal>0 else -1
            counts[key][0]+=action!=int(h>0)*2-1
            counts[key][1]+=action*h
            counts[key][2]+=action*m
    shrunk=sensor((-1,3),(3,4))
    shrink_child,sc=discover(shrunk,parent);shrink_reset,sr=discover(shrunk)
    collision1=sensor((1,1,-1),(1,-1,2));collision2=sensor((1,1,-1),(-1,1,2))
    assert all(collision1(t)==collision2(t) for t in range(12))
    return dict(parent=pack(parent),child=pack(child),parent_readings=n0,extension_readings=n1,
                direct_readings=n2,old_gain=str(old_norm),new_gain=str(norm),
                production_filter=pack(power),absolute_errors={k:str(v) for k,v in max_errors.items()},
                totals=counts,shrink=dict(inherited_discovery=sc,reset_discovery=sr,
                inherited_use=len(shrink_child),reset_use=len(shrink_reset)))
if __name__=='__main__':print(json.dumps(main(),indent=2))
