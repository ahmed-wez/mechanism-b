"""Independent paired-profile decision calculation and exact task-frequency boundary."""
from fractions import Fraction as F
from itertools import product,combinations
from functools import reduce
from math import prod
import json
from pathlib import Path
from selection import EVENTS,WEIGHTS

def cases(n):
    counts={}
    for e in product(range(8),repeat=n):
        t=tuple(EVENTS[i] for i in e)
        w=prod(WEIGHTS[i] for i in e)
        hist=tuple((u,v) for d,u,v in t)
        c=sum(d for d,u,v in t)%2
        row=counts.setdefault(hist,[0,0]);row[c]+=w
    return counts

def check(weights,q):
    profiles=list(product((0,1),repeat=2));best=-1;private=-1;any_off=None
    human=0
    for hist,m in weights.items():
        h=sum(u for u,v in hist)%2;y=sum(v for u,v in hist)%2
        human+=q*m[h]+(1-q)*sum(m)*(y==h)
    for a,b in combinations(profiles,2):
        v=0;smallest=None
        for hist,m in weights.items():
            h=sum(u for u,v in hist)%2;y=sum(v for u,v in hist)%2
            pay=[q*m[p]+(1-q)*sum(m)*(z==y) for p,z in (a,b)]
            v+=max(pay)
            for k,g in enumerate((a,b)):
                if g!=(h,h):
                    loss=max(pay)-pay[k];smallest=loss if smallest is None else min(smallest,loss)
        best=max(best,v);private=max(private,v-smallest)
    den=sum(sum(m) for m in weights.values())
    return tuple(x/den for x in (human,best,private))
def main():
    results=json.loads(Path('optima.json').read_text());bounds={}
    for n in (1,2,3,4):
        w=cases(n);h,v,p=check(w,F(7,8));r=results[str(n)]
        assert str(v)==r['upper'] and str(p)==r['off_upper']
        odd=n if n%2 else n-1
        conf=F(2,5)**odd*F(10,11)**(n-odd)
        threshold=1/(1+conf)
        hh,vv,pp=check(w,threshold);assert hh==vv==pp
        hh,vv,pp=check(w,(1+threshold)/2);assert hh==vv and pp<hh
        assert check(w,F(1))[0]==check(w,F(1))[1]
        bounds[n]=str(threshold)
    Path('boundary.json').write_text(json.dumps(bounds,indent=2));print(bounds)
if __name__=='__main__':main()
