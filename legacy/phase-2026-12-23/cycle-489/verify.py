"""Independent probability-generating-function certificate on the physical event law."""
from fractions import Fraction as F
from itertools import product
from math import comb
from pathlib import Path
import json

here=Path(__file__).resolve().parent
report=json.loads((here/'results.json').read_text())
old=json.loads((here/'tails.json').read_text())
rank=[1,2,0]
gaps=list(map(F,report['reduced_tail_gains']))
tails=[F(1)]+gaps+[F(0)]
s=F(773,1024)
p0=[comb(16,i)*s**i*(1-s)**(16-i) for i in range(17)]
p1=[v+(tails[i] if i else 0)-tails[i+1] for i,v in enumerate(p0)]
assert sum(p1)==1 and all(x>0 for x in p1)
def pgfs(z):
    a=[0]*3;b=[0]*3;v=[0]*3;full=0
    for event in product((0,1),repeat=6):
        d,u,w,e,t,f=event
        mult=(7 if d==u else 1)*(3 if d==w else 1)*(7 if e==t else 1)*(3 if e==f else 1)
        typ=int(u!=w)+int(t!=f)
        ref=u^t
        for role,chance,answer in [(0,7,d^e),(1,1,w^f)]:
            pr=F(mult*chance,32768)
            a[typ]+=pr*(z if ref==answer else 1)
            b[typ]+=pr*(z if ref!=answer else 1)
            v[typ]+=pr*(z if (ref^role)==answer else 1)
            full+=pr*(z if (w^f if role else ref)==answer else 1)
    return a,b,v,full
def forced(a,b,n):
    ans=0;later=0
    for k in reversed(rank):
        ans+=b[k]*sum(later**j*(later+a[k])**(n-1-j) for j in range(n))
        later+=a[k]
    return ans
for z in range(29):
    a,b,v,full=pgfs(z)
    h=sum(a)
    if z<=16:
        fitted=(h**8+255*forced(a,b,8))*full**8/256
        assert fitted==sum(p*z**i for i,p in enumerate(p1))
    flag=sum(comb(5,j)*(v[1] if j>=3 else a[1])**j*
             ((v[0]+v[2]) if j>=3 else (a[0]+a[2]))**(5-j) for j in range(6))
    assert (h**6+3*forced(a,b,6))*h**12*flag**2/4==sum(F(p)*z**i for i,p in enumerate(old['pooled']))
print('Verified entire old count distribution and new reduced distribution by exact polynomial identity.')
