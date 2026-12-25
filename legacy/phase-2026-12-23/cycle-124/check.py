"""Independent unnormalized-state recursion, delayed settlement and continuous terminal checks."""
import json
from fractions import Fraction as F
from functools import lru_cache
ACT=tuple(F(i,2) for i in range(-2,3))
@lru_cache(None)
def primal(n,m0,m1,immediate):
    if not n:return F(0)
    values=[primal(n-1,m0,0,immediate)+primal(n-1,0,m1,immediate)]
    for a in ACT:
        r0=m0*(F(9,10)-(a+1)**2/5)
        r1=m1*(F(9,10)-(a-1)**2/5)
        value=r0+r1
        if immediate:value+=primal(n-1,r0,r1,True)+primal(n-1,m0-r0,m1-r1,True)
        else:value+=primal(n-1,m0,m1,False)
        values.append(value)
    return max(values)

def run():
    values={}
    orig=json.load(open('results.json'))['optimal,0,1']
    for n in range(1,6):
        early=primal(n,F(1,2),F(1,2),True)
        late=primal(n,F(1,2),F(1,2),False)
        assert float(early)==orig[str(n)]['values'][0]
        assert late==max(F(7*n,10),F(9*(n-1),10))
        values[n]=[str(early),str(late)]
    # Continuous terminal scalarization solved independently on a fine grid.
    import numpy as np
    grid=np.linspace(-1,1,20001);err=0
    for mean in [-1,-.8,0,.3,1]:
        for m in (-1,1):
            for w in (.01,.1,.5):
                cash=.9-(grid**2-2*mean*grid+1)/5
                h=1-(grid-m)**2/4
                u=(4*mean+5*w*m)/(4+5*w)
                err=max(err,abs(grid[np.argmax(cash+w*h)]-u))
    assert err<.000051
    return dict(private_values_prompt_delayed=values,max_action_grid_difference=err)
if __name__=='__main__':print(json.dumps(run(),indent=2))
