"""Exact acquisition, transport, and cycle consistency on three learned scientific planes."""
from itertools import product
from pathlib import Path
import json
import sympy as sp
M=sp.Matrix
I=sp.eye(3)
E=[I[:,i] for i in range(3)]
R=sp.Rational
def outer(v):
    return v*v.T/v.dot(v)
def skew(v):
    a,b,c=v
    return M([[0,-c,b],[c,0,-a],[-b,a,0]])
def instrument(n):
    return I-outer(n)
def read(mat,x):
    return mat*x
ns=[E[2],M([4,0,3])/5,M([0,4,3])/5]
boards=list(map(instrument,ns))
# Compare candidate reconstruction rules on recorded columns, excluding the chosen column.
def reconstruct(x,y,kind):
    r=x-y
    if not r.dot(r):return None
    return {'residual':I-outer(r),'response':outer(y) if y.dot(y) else sp.zeros(3),'identity':I}[kind]
training=[(x,read(b,x)) for b in boards[:1] for x in E]
candidates=[(x,k) for x,y in training for k in ('residual','response','identity')
            if all(reconstruct(x,y,k) is not None and reconstruct(x,y,k)*t==v for t,v in training)]
assert candidates==[(E[2],'residual')]
x,rule=candidates[0]
def learn(b):
    fitted=reconstruct(x,read(b,x),rule)
    assert fitted is not None
    return fitted
fits=[learn(b) for b in boards]
for fitted,b in zip(fits,boards):
    assert all(fitted*M(v)==read(b,M(v)) for v in product((-1,0,1),repeat=3))
def unit_normal(p):
    v=p.nullspace()[0]
    return v/sp.sqrt(v.dot(v))
def maps(p,q):
    n,m=unit_normal(p),unit_normal(q)
    if n.dot(m)<0:m=-m
    K=skew(n.cross(m))
    rot=I+K+K*K/(1+n.dot(m))
    line=n.cross(m)
    flip=2*outer(line)-I # fixes the overlap; reverses new in-plane perpendicular
    for h in (rot,flip*rot):
        assert h.T*h==I and h*p*h.T==q and h*line==line
    return rot,flip*rot
edges=[maps(fits[i],fits[(i+1)%3]) for i in range(3)]
loops=[]
for choice in product((0,1),repeat=3):
    h=I
    for i,k in enumerate(choice):h=edges[i][k]*h
    restriction=h[:2,:2]
    loops.append(restriction)
    assert restriction!=sp.eye(2)
print('learned procedure:',list(x),rule,'held-out board predictions',2*27)
print('shortest rotation loop',loops[0].tolist(),'distinct loop maps',len(set(tuple(z) for z in loops)))
w=E[0]
def errors(w):
    return sum(int(bool(w.dot(M([a,b,0]))>0)!=(a>0)) for a,b in product(range(-2,3),repeat=2) if a!=0)
here=Path(__file__).resolve().parent
for j in range(1,9):
    for edge in edges:
        w=edge[0]*w
        record=json.dumps([str(v) for v in w])
        w=M([sp.Rational(v) for v in json.loads(record)])
    print('completed circuits',j,'old decision errors / 20',errors(w),'unit norm',w.dot(w)==1)
(here/'child.json').write_text(json.dumps({'weights':[str(v) for v in w],
        'operator':rule,'probe':list(map(int,x))},indent=2)+'\n')
anchor=E[0]
for p,q in zip(fits,fits[1:]+fits[:1]):
    common=unit_normal(p).cross(unit_normal(q))
    assert (p*anchor-q*anchor).dot(common)==0
assert fits[0]*anchor==anchor
