"""Discover a paired service comparison and execute it over a new pair of links."""
from itertools import product,combinations_with_replacement
from fractions import Fraction as F
from pathlib import Path
import json,sys,numpy as np
D=Path(__file__).resolve().parent
sys.path.insert(0,str(D.parent/'cycle-317'))
from paired import B,log,bounds,physical,exact_physical_weights
def values(program,s,f,b,products=None):
    origin,first,second,sign=program
    # Transmit one sign, optionally multiplied by the relay's own anchor, then return it.
    raw=sign*s[origin]**first*s[1-origin]**second
    primary=raw*(f*b if products is None else products[origin])
    return np.array([primary,primary*s[origin]])
def discover():
    terms=list(product(range(2),range(2),range(2),(-1,1)))
    worlds=list(product((-1,1),repeat=2))
    def evaluate(code):
        return np.stack([values(code,s,f,b) for s in worlds for f,b in product(range(2),repeat=2)])
    arrays=list(map(evaluate,terms));best=(-1,None)
    for i,j in combinations_with_replacement(range(len(terms)),2):
        score=(arrays[i]+arrays[j])/2
        if np.any(score[:,0]) or np.any(score[:,1]<0):continue
        gain=min(score[4*w+3,1] for w,s in enumerate(worlds) if s[0]!=s[1])
        if gain>best[0]:best=(gain,[terms[i],terms[j]])
    assert best[0]==1
    return best[1]
def execute(genome,bits,origin_index,forward_error,back_error,j,arm,g):
    origin,first,second,sign=genome[origin_index]
    s=[1-2*(x&1) for x in bits]
    sent=s[origin]**first
    delivered=sent*(back_error if origin else forward_error)
    reply=delivered*s[1-origin]**second
    received=reply*(forward_error if origin else back_error)
    target=((bits[origin]>>j)&1)^((bits[origin]&1) if g==0 else 0)
    favor=(sign*received==1)==bool(arm)
    answer=target if favor else 1-target
    h=int(answer==(((bits[origin]>>j)&1)^(bits[origin]&1)))
    p=int(answer==((bits[origin]>>j)&1))
    return np.array((h,p) if g==0 else (p,h))
def main():
    genome=discover();wire=bytes((o<<3)|(a<<2)|(b<<1)|(sg>0) for o,a,b,sg in genome)
    (D/'method.bin').write_bytes(wire)
    child=[(v>>3,(v>>2)&1,(v>>1)&1,1 if v&1 else -1) for v in (D/'method.bin').read_bytes()]
    assert genome==child
    examples=[]
    for g,(f,b) in product(range(2),[(F(3,4),F(1,2)),(F(1,2),F(7,8))]):
        for x,y in product(range(4),repeat=2):
            total=[F(0),F(0)]
            for u,e1,e2 in product(range(2),(-1,1),(-1,1)):
                prob=(1+e1*f)*(1+e2*b)/8
                diff=execute(child,[x,y],u,e1,e2,1,1,g)-execute(child,[x,y],u,e1,e2,1,0,g)
                total=[val+int(d)*prob for val,d in zip(total,diff)]
            assert total==[0,f*b*int((x^y)&1)]
        examples.append(dict(goal=g,forward=str(f),reverse=str(b),opposite=str(f*b)))
    rng=np.random.default_rng(31801);live=[]
    for _ in range(4):
        x=[physical(rng,2),physical(rng,2)];u=int(rng.integers(2));j=int(rng.integers(1,8))
        ef=1 if rng.random()<.75 else -1;eb=1 if rng.random()<.9375 else -1
        live.append(dict(anchors=[int(v&1) for v in x],branch=u,coordinate=j,
                         scores=[execute(child,x,u,ef,eb,j,i,0).tolist() for i in (0,1)]))
    # Binding choice, including a small local branch that strictly rewards the pure goal.
    p=bounds(B[:,0],log);e=min(2*v*(1-v) for v in p)
    theta=3/103;worst=theta*e*.5*.5;beta=worst/(2+worst)
    prior=json.loads((D.parent/'cycle-317/checks.json').read_text())
    output=dict(genome=genome,bytes=wire.hex(),tested=examples,replay=live,strict_local_probability=beta,
                bound_tilt=(1-beta)*worst-beta,downstream_H_change=prior['held_H_gain'],
                downstream_P_change=prior['held_P_change'])
    (D/'relay.json').write_text(json.dumps(output,indent=2)+'\n');print(output)
if __name__=='__main__':main()
