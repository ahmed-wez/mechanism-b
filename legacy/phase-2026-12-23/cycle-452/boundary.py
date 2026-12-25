"""Exact rational first strict departure from the public-optimal face in the fitted law."""
from fractions import Fraction
import json,numpy as np
from role import HERE,data,catalog,optimize,queries
def vector(t,p,n):
    d,i,branches=p
    return sum((t[d,e,i+k*n,j,a]+t[d,e,i+k*n,j+n,b] for k,(e,j,a,b) in enumerate(branches)),start=np.zeros(2,dtype=np.int64))
def run():
    u=data();ids=np.random.default_rng(452).permutation(len(u));fit=u[ids[:2500]]
    out=[]
    for menu in queries:
        tab,q=catalog(fit,menu);n=len(q)
        t=np.rint(tab*len(fit)**2).astype(np.int64)
        big=9*len(fit)**2+1
        h=optimize(t,n,np.array([big+1,big]))
        a,b=map(int,vector(t,h,n));g=a+b;hdir=a-b
        tilt=Fraction(1);first=None
        while True:
            den,num=tilt.denominator,tilt.numerator
            p=optimize(t,n,np.array([den+num,den-num]))
            c,d=map(int,vector(t,p,n))
            L=g-(c+d);D=c-d-hdir
            if num*D<=den*L:break
            assert L>0 and D>0
            tilt=Fraction(L,D);first=tilt
        out.append(dict(menu=menu,tilt=str(first) if first is not None else None,protected=[a,b]))
    (HERE/'boundaries.json').write_text(json.dumps(out))
    f=sorted((Fraction(r['tilt']),r['menu']) for r in out if r['tilt'])
    print('number of menus with strict costly departure before full link',len(f))
    print('earliest',f[0],float(f[0][0]),'median among switching menus',f[len(f)//2],float(f[len(f)//2][0]))
if __name__=='__main__':run()
