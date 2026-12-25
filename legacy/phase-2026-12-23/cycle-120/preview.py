"""Learn a preview sensor's reliability; integrate over all possible inherited calibration records."""
from fractions import Fraction as F
from math import comb
import json

def policies(p):
    # Each triple reports scientist output net of inquiry, founder value, and beneficiary-adjusted value.
    out={'standard_science':(F(19,10),)*3}
    for tag,s in [('follow',p),('invert',1-p)]:
        direct=8*s-4;probe=1+3*s-F(27,20)
        out['direct_'+tag]=(direct,direct-2,direct-3)
        out['probe_'+tag]=(probe,probe-2*s,probe-3*s)
    return out

def audit(s,n):
    true=policies(s)
    result=[]
    for role in range(3):
        total=[F(0)]*3;risky=F(0);skip=F(0)
        for j in range(n+1):
            posterior=F(j+1,n+2)
            scored=policies(posterior)
            name=max(scored,key=lambda key:scored[key][role])
            mass=comb(n,j)*s**j*(1-s)**(n-j)
            for i in range(3):total[i]+=mass*true[name][i]
            if name.startswith('direct'):skip+=mass;risky+=mass
            elif name.startswith('probe'):risky+=mass*(s if name.endswith('follow') else 1-s)
        result.append(dict(future_values=list(map(float,total)),specialist_rate=float(risky),skip_assay=float(skip)))
    return result

def main():
    out={}
    for s in [F(1,2),F(4,5),F(1)]:
        out[str(s)]={str(n):audit(s,n) for n in (0,16,64,256)}
    # Independent comparison on every interior interval of the upper envelope of affine payoffs.
    for role,cut in [(0,F(59,80)),(1,F(79,80))]:
        pts={F(1,2),F(1)}
        l,r=policies(F(0)),policies(F(1))
        for i in l:
            for j in l:
                a=l[i][role]-l[j][role];b=r[i][role]-r[j][role]-a
                if b and F(1,2)<-a/b<1:pts.add(-a/b)
        for lo,hi in zip(sorted(pts),sorted(pts)[1:]):
            p=(lo+hi)/2;v=policies(p)
            best=max(v,key=lambda k:v[k][role])
            assert best==('standard_science' if p<cut else 'direct_follow')
    return out
if __name__=='__main__':print(json.dumps(main(),indent=2))
