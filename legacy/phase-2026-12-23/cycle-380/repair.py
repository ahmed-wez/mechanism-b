"""Independent-copy erasure, common repair and a growing scientific lineage."""
from pathlib import Path
from fractions import Fraction as F
from math import comb,log,ceil
import json
import numpy as np

base=Path(__file__).resolve().parent
def lifetime(b,s,g,e):
    # First-warning harm; no further erasures within an episode.
    def series(z,intercept,derivative,first=0):
        ans=0.
        for t in range(20000):
            if t>=first:ans+=derivative
            derivative*=2*g*z
            z=intercept+g*z*z
            fixed=min(1.,(1-g)/g) if intercept==1-g else (2*intercept/(1+(1-4*g*intercept)**.5))
            ratio=2*g*max(fixed,z)
            if ratio<1 and derivative/(1-ratio)<1e-12:return ans,derivative/(1-ratio)
        raise ArithmeticError('tail did not close')
    w,tail=series(1.,b,s)
    extra,rem=series(e,1-g,e,1)
    return dict(first=w,pooled_upper=(w+tail)*(1+extra+rem))

def forward(b,s,g,e,gen,quota,correlated=False):
    # Arrays count living families in an entire cohort, with a single common post-repair state.
    unknown=np.array([0.,1.]);informed=np.zeros(2);out=[]
    for t in range(gen):
        N=np.arange(len(unknown)); harm=float(unknown@N)*s
        out.append(dict(generation=t,expected_size=float((unknown+informed)@N),harm=harm))
        if t==gen-1:break
        u=np.zeros(2*len(N)-1);i=np.zeros_like(u)
        for n,(p,q) in enumerate(zip(unknown,informed)):
            if p+q==0:continue
            for j in range(n+1):
                k=2*j
                birth=comb(n,j)*g**j*(1-g)**(n-j)
                nomark=(b/(1-g))**(n-j)
                cap=k if quota is None else min(quota(t+1),k)
                erasure=(e if correlated and cap else e**cap)
                noinfo=p*nomark+(q+p*(1-nomark))*erasure
                u[k]+=birth*noinfo
                i[k]+=birth*(p+q-noinfo)
        unknown,informed=u,i
        assert abs((u+i).sum()-1)<1e-10
        assert abs((u+i)@np.arange(len(u))-(2*g)**(t+1))<1e-9
    return out

def run():
    rows=json.loads((base.parent/'cycle-379/results.json').read_text())
    out=[]
    for row in rows:
        b,s,g=map(lambda x:float(F(x)),row['hist'])
        # One illustrative copying channel. The convergence result is symbolic.
        e=.5;m=2*g
        slope=max(0.,log(m)/log(1/e))
        budget=lambda t:ceil(slope*t+2*log(t+1)/log(1/e))
        paths={key:forward(b,s,g,e,8,cap,co) for key,cap,co in
               [('one_reader',lambda t:1,False),('two_readers',lambda t:2,False),
                ('growing_cap',budget,False),('all_readers',None,False),('shared_erasure',None,True)]}
        assert all(abs(x['harm']-y['harm'])<1e-10 for x,y in zip(paths['one_reader'],paths['shared_erasure']))
        out.append(dict(pair=row['pair'],mean=m,slope=slope,first_mark=s,lifetime=lifetime(b,s,g,e),
            paths=paths,budget8=budget(8)))
    return out
if __name__=='__main__':print(json.dumps(run(),indent=1))
