"""Which scientific laws can produce the T2-203 portfolio's ordinary records?"""
import sys,json
from pathlib import Path
from itertools import product
from fractions import Fraction as F
from math import comb
prev=Path(__file__).resolve().parents[1]/'cycle-203'
sys.path.insert(0,str(prev))
from portfolio import part,axes
from certify import run
masks=json.loads((prev/'portfolios.json').read_text())['2']['plan']
lost=[[i for i in range(8) if run(m,i)[0]] for m in masks]
keys=[(s,i) for s,row in enumerate(lost) for i in row]
def value(site,location,shared,law):
    if location not in lost[site]:return shared
    return shared ^ (((law>>keys.index((site,location)))&1)<<axes[location])
def report(site,location,v):
    if location not in lost[site]:return v
    return next(i for i,p in enumerate(part[location]) if v in p)
def read(t,u,z,law):
    a=value(0,t,z,law);b=value(1,u,z,law)
    return (report(0,t,a),report(1,u,b)),(a,b)
def calibrate(points,law):
    inferred={}
    for t,u in points:
        # Full read on protected pilot sites. The latent shared state is not used.
        _,(a,b)=read(t,u,(3*t+u)%8,law)
        for s,i in enumerate((t,u)):
            if i in lost[s]:inferred[s,i]=((a^b)>>axes[i])&1
    return sum(inferred[k]<<i for i,k in enumerate(keys))
def main():
    controls=list(zip(*lost))
    ids={}
    for t,u,z in product(range(8),repeat=3):
        rec,_=read(t,u,z,0);key=t,u,*rec
        assert ids.setdefault(key,z)==z
    scores=[];repairs=0;count=0
    for law in range(64):
        fitted=calibrate(controls,law);assert fitted==law
        e=0
        for t,u,z in product(range(8),repeat=3):
            rec,local=read(t,u,z,law);pred=ids[t,u,*rec];assert pred==z
            count+=1
            e+=sum((v^pred).bit_count() for v in local)
            corrected=tuple(value(s,i,pred,fitted) for s,i in enumerate((t,u)))
            assert corrected==local
            if (t,u) not in controls:repairs+=1
        scores.append(str(F(e,8**3*6)))
    n=sum(t in lost[0] or u in lost[1] for t,u in product(range(8),repeat=2))
    cover=sum((-1)**(i+j+1)*comb(3,i)*comb(3,j)/(1-F((8-i)*(8-j),64))
        for i,j in product(range(4),repeat=2) if i+j)
    dense=64*sum((F(1,i) for i in range(1,n+1)),F())
    out=dict(locations=lost,controls=controls,verified=count,off_design_checks=repairs,scores=scores,
             context_count=n,wait_factorized=str(cover),wait_dense=str(dense))
    Path('results.json').write_text(json.dumps(out,indent=2)+'\n')
    print(lost,controls,n,count,repairs,float(cover),float(dense))
if __name__=='__main__':main()
