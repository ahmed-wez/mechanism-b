"""Backward induction for voluntary shared protection and the first safe order."""
from decimal import Decimal as D, getcontext
from fractions import Fraction as F
from pathlib import Path
import json
getcontext().prec=75
root=Path(__file__).resolve().parent

def next_failure(f,p,limit):
    # Uniform public benefit in [0,1]. A supplier who declines benefits
    # anyway whenever someone later pays. Integrate min(f,(p-w)_+) over w.
    if not limit:return min(f,p)
    def integral(x):
        if x<=0:return x*0
        if x<f:return x*x/2
        return f*x-f*f/2
    return (integral(p)-integral(p-limit))/limit

def queue(n,p,limit):
    failure=D(1);contacts=D(0)
    for _ in range(n):
        new=next_failure(failure,p,limit)
        contacts=1+new/failure*contacts if failure else D(1)
        failure=new
    return failure,contacts

def run():
    p=D('1.25');results={}
    for l in ('0','0.75','1.25','2'):
        results[l]={}
        for n in (1,8,32,256,1024):
            f,t=queue(n,p,D(l))
            results[l][n]=dict(missing=float(f),contacts=float(t),per_generation=float(n*f),
                                organizer_margin=float((1-f)/16-t/128))
    # Independent rational integration by splitting at the posted ask and
    # at the point where even the highest public benefit cannot justify it.
    for f in (F(1),F(2,3),F(1,8)):
        for l in (F(3,4),F(5,4),F(2)):
            p0=F(5,4); ends=sorted({F(0),l,*[x for x in (p0,p0-f) if 0<x<l]})
            area=F(0)
            for a,b in zip(ends,ends[1:]):
                heights=[min(f,max(F(0),p0-w)) for w in (a,b)]
                area+=(b-a)*sum(heights)/2
            assert next_failure(f,p0,l)==area/l
    assert results['0'][32]['missing']==1
    assert results['0.75'][1024]['missing']>=.5
    return results
if __name__=='__main__':
    out=run();(root/'entry.json').write_text(json.dumps(out,indent=2)+'\n')
    print({k:v[32] for k,v in out.items()})
