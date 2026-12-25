"""Replay packet bytes against the acquired physical response, with independent state noise."""
from pathlib import Path
from itertools import product
from fractions import Fraction as F
import json
HERE=Path(__file__).resolve().parent
instrument=(HERE.parent/'cycle-306/instrument.bin').read_bytes()[0]
def sensor(z,m):
    return instrument>>(4*z+2*m)&1 # calibrated (zero) wiring
def simulate(packet,steps,noise,extra_log=False):
    init,d0,d1,u0,u1=packet
    distribution={(x,(init>>x)&1,0):F(1,8) for x in range(8)}
    for _ in range(steps):
        new={}
        for (x,y,log),p in distribution.items():
            for d,flip in product(range(8),range(2)):
                v=(u0,u1)[y^flip]>>d&1
                if extra_log:v=y^flip
                key=(x^d,v,log^d if extra_log else 0)
                new[key]=new.get(key,0)+p*(noise if flip else 1-noise)/8
        distribution=new
    result=[0,0,0]
    for (x,y,log),p in distribution.items():
        for j,z in product(range(3),range(2)):
            mandate=x>>j&1
            obs=sensor(z,mandate)
            estimate=((d0,d1)[y]^log)>>j&1
            act=obs^estimate
            for i,success in enumerate((act==z,act==z^mandate,obs==z^mandate)):
                result[i]+=p*success/6
    return result
out={}
for name in ['batch','live']:
    packet=(HERE/(name+'.bin')).read_bytes()
    for steps,e,log in [(0,F(0),False),(1,F(0),False),(2,F(0),False),(3,F(1,8),False),(2,F(0),True)]:
        vals=simulate(packet,steps,e,log)
        out[str((name,steps,str(e),log))]=list(map(str,vals))
        assert vals[2]==1
        if name=='live' and steps and not log:
            assert vals[0]==F(1,2)+(1-2*e)**steps/6
        if name=='batch' and log:assert vals[0]==F(3,4)
print(out)
(HERE/'checks.json').write_text(json.dumps(out,indent=2)+'\n')
