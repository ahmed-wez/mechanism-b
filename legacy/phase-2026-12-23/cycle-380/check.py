"""Explicit service execution and small-cohort enumeration of erasures and panel types."""
import json,itertools,sys
from fractions import Fraction as F
from pathlib import Path
from collections import defaultdict
from math import prod
base=Path(__file__).resolve().parent
sys.path.insert(0,str(base.parent/'cycle-379'))
from audit import examine
from renewal import exact_physical_weights,TABLES

def explicit(hist,cap):
    b,s,g=map(F,hist);dist={(1,False):F(1)};totals=[]
    for t in range(4):
        damage=sum(prob*n*s*(not known) for (n,known),prob in dist.items());totals.append(float(damage))
        if t==3:break
        new=defaultdict(F)
        for (n,known),prob in dist.items():
            for outcomes in itertools.product(range(3),repeat=n):
                count=2*outcomes.count(2);offered=known or 1 in outcomes
                p=prob*prod((b,s,g)[k] for k in outcomes)
                slots=min(cap,count)
                for erased in itertools.product((False,True),repeat=slots):
                    new[count,offered and not all(erased)]+=p/(2**slots)
        dist=new
    return totals
if __name__=='__main__':
    rows=json.loads((base.parent/'cycle-379/results.json').read_text())
    res=json.loads((base/'results.json').read_text());law=exact_physical_weights()
    acquired=json.loads((base.parent/'cycle-379/checks.json').read_text())['acquired']['packet']['tree']
    outputs=[]
    for row,r in zip(rows,res):
        risk=row['pair'];safe=json.loads(json.dumps(row['informed']['tree']))
        blind=acquired if row==rows[0] else row['witnessed_service']['tree']
        saved=0
        for w,m in enumerate(law):
            if not m:continue
            old,flag,_=examine(blind,w);new,_,_=examine(safe,w)
            def out(a):
                damage=any(x and TABLES[w,risk[x-1]] for x in a)
                viable=sum(int(TABLES[w,2*x-2]) for x in a if x)*(not damage)
                return damage,viable
            h,k=out(old);d,l=out(new);assert flag==bool(h) and not d and k==l
            saved+=int(m)*(int(h)-int(d))
        for cap,key in [(1,'one_reader'),(2,'two_readers'),(8,'all_readers')]:
            assert all(abs(a-v['harm'])<1e-11 for a,v in zip(explicit(row['hist'],cap),r['paths'][key]))
        outputs.append(dict(pair=risk,repair_avoids_per_unknown_family=str(F(saved,int(law.sum())))))
    print(json.dumps(outputs,indent=1))
