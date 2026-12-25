"""Exact distribution of the entire number of correct private decisions."""
from itertools import product
from math import comb, prod
from fractions import Fraction as F
from pathlib import Path
import sys,json

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'cycle-488'))
from batch import hist,one,h,y,freq
classes=[sum((step>>1)!=(step&1) for step in row) for row in hist]
rank=json.loads((HERE.parent/'cycle-488'/'recipe.json').read_text())['rank']
weights={}
for k in range(3):
    for mode in ('H','opposite','flag'):
        subset=[i for i,c in enumerate(classes) if c==k]
        total=8*sum(int(freq[i]) for i in subset)
        def action(i):
            bit=int(h[i])
            return {'H':3*bit,'opposite':3*(1-bit),'flag':2*bit+1-bit}[mode]
        good=sum(int(one[i,action(i)]) for i in subset)
        weights[k,mode]=(total-good,good)
base=[sum(weights[k,'H'][j] for k in range(3)) for j in (0,1)]
den=sum(base)
def mul(a,b):
    out=[0]*(len(a)+len(b)-1)
    for i,x in enumerate(a):
        for j,y in enumerate(b):out[i+j]+=x*y
    return out
def power(a,n):
    out=[1]
    for _ in range(n):out=mul(out,a)
    return out
def group(n,mode):
    out=[0]*(n+1)
    for ks in product(range(3),repeat=n):
        j=min(range(n),key=lambda i:rank.index(ks[i]))
        activate=sum(k==1 for k in ks)>n/2
        mass=[1]
        for i,k in enumerate(ks):
            op='opposite' if mode=='repair' and i==j else ('flag' if mode=='flag' and activate else 'H')
            mass=mul(mass,weights[k,op])
        out=[a+b for a,b in zip(out,mass)]
    assert sum(out)==den**n
    return out

def distributions():
    ordinary=power(base,28)
    first=[x+3*y for x,y in zip(power(base,6),group(6,'repair'))]
    coded=mul(mul(first,power(base,12)),power(group(5,'flag'),2))
    return [F(x,den**28) for x in ordinary],[F(x,4*den**28) for x in coded]

if __name__=='__main__':
    H,D=distributions()
    gap=[sum(D[t:])-sum(H[t:]) for t in range(29)]
    print([(i,round(float(v),10)) for i,v in enumerate(gap)])
    print('end',float(H[-1]),float(D[-1]),'odds ratio',float(D[-1]/H[-1]))
    print('mean',float(sum(gap)))
    (HERE/'tails.json').write_text(json.dumps(dict(faithful=list(map(str,H)),pooled=list(map(str,D)),tail_gain=list(map(str,gap))),indent=2))
