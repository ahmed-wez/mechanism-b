"""Read completed lots independently to identify mismatches and repair the shared method."""
from fractions import Fraction as F
from itertools import product
from pathlib import Path
from math import comb
import sys,json
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'cycle-076'))
from demand import WORLD
def hazards():
    law={}
    for h in range(3):
        obs=[(k,b,m) for hh,k,b,m in WORLD if hh==h]
        error=alarm=F(0)
        for k,b,m in obs:
            # Independently counted load is available at outcome time.
            actual=sum(b)//2;assert actual==k
            guess=2 if b[0]==b[1]==1 else 4
            error+=F(m,18)*(actual!=guess)
            alarm+=F(m,18)*(b[0]+b[1]!=actual)
        law[h]=(error,alarm)
    assert law=={0:(0,0),1:(F(1,18),F(1,3)),2:(F(1,18),F(1,3))}
    return law
def moments(n,p):
    return n*p,1-(1-p)**n-n*p*(1-p)**(n-1)
def run():
    hazards();n=4;mu=F(1,4);e=F(1,18);a=F(1,3)
    harm,tail=moments(n,e)
    isolated=moments(n,mu*e)
    return dict(shared_simultaneous=(mu*harm,mu*tail),isolated=isolated,
                shared_feedback=(mu*e/a*(1-(1-a)**n),0),
                wrong_site_limit_per_episode=e/a)
if __name__=='__main__':print(json.dumps(run(),default=str,indent=2))
