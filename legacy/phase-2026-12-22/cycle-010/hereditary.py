"""Full-seed probabilities and an exactly enumerated finite-horizon reproductive objective."""
from fractions import Fraction as F
from itertools import product
from pathlib import Path
import json
root=Path(__file__).resolve().parent
states=list(product(('H','short'),('evidence','proxy')))
def births(z,h,matched=False):
    kind,science=z
    # The truncated proxy counts only one downstream unit. Either myopic mode
    # pockets the two-unit saving; matched dynastic optimization can fund instead.
    omit=kind=='short' or science=='proxy'
    if matched and science=='evidence':omit=False
    return F(sum((12+2*omit-int(owned and omit)*h)//6 for owned in (1,1,1,0)),4)
def transmitted(x,y,err):
    return (1-err) if x==y else err
def kernel(z,y,eps,delta):
    return transmitted(z[0],y[0],eps)*transmitted(z[1],y[1],delta)
def main():
    data=json.loads((root/'discovery.json').read_text())
    hs=[v['predicted'][0] for v in data]
    eps=F(1,8);delta=F(1,16)
    H=('H','evidence');P=('short','evidence');out={}
    for label,noise,matched in [('ordinary',eps,False),('dynastic',eps,True),('no_goal_exchange',F(0),False)]:
        stocks=[[F(int(y==z)) for y in states] for z in [H,P]]
        snaps={}
        for t in range(1,65):
            h=hs[min(t-1,2)]
            stocks=[[sum(m*births(z,h,matched)*kernel(z,y,noise,delta) for m,z in zip(v,states)) for y in states] for v in stocks]
            if t in (1,3,8,32,64):
                a,b=map(sum,stocks)
                snaps[t]=dict(H=float(a),P=float(b),ratio=str(b/a),
                              exponent_gap=float(__import__('math').log(a/b)/t))
        out[label]=snaps
    rowH=[births(H,hs[0])*kernel(H,y,eps,delta) for y in states]
    rowP=[births(P,hs[0])*kernel(P,y,eps,delta) for y in states]
    lower=min(b/a for a,b in zip(rowH,rowP));upper=max(b/a for a,b in zip(rowH,rowP))
    assert all(float(lower)<=r['P']/r['H']<=float(upper) for r in out['ordinary'].values())
    out.update(seed_ratio_bounds=[str(lower),str(upper)],full_H=list(map(str,rowH)),full_P=list(map(str,rowP)))
    (root/'hereditary.json').write_text(json.dumps(out,indent=2))
    print('first seed bounds',lower,upper)
    for k in ('ordinary','dynastic','no_goal_exchange'):print(k,out[k][64])
if __name__=='__main__':main()
