"""Separate compiler in physical units: maximize justified service, then minimize reads."""
from fractions import Fraction as F
from itertools import product
from functools import cache
import json
from pathlib import Path

settings=(-5,-4,-3,-2,0,2,4,6,7)
def run(expanded):
    results=[0]*5  # authorized, unsafe, avoidable with truth, inspections, tasks
    for offset,power in product((0,1,-1),(-6,3)):
        responses=[]
        for v,i in product((-3,6),repeat=2):
            if v+i!=power:continue
            initial_v,initial_i=F(10)**(v+offset),F(10)**(i-offset)
            for slope in (-1,0,1):
                for changed in range(1+int(expanded and slope==-1 and power==3)):
                    responses.append(tuple(initial_v*(F(10)**x/initial_i)**slope*
                                           (2 if changed and x>=4 else 1) for x in settings))
        count=len(responses)
        root=(1<<count)-1
        for t,setting in enumerate(settings):
            safe= sum(1<<j for j,r in enumerate(responses) if r[t]*F(10)**setting<=1000)
            tests=[]
            for z,x in enumerate(settings):
                admissible=sum(1<<j for j,r in enumerate(responses) if r[z]*F(10)**x<=1000)
                # Include all thresholds between adjacent predicted real measurements.
                for c in sorted({r[z] for r in responses})[:-1]:
                    yes=sum(1<<j for j,r in enumerate(responses) if r[z]<=c)
                    tests.append((admissible,yes))
            @cache
            def best(mask):
                n=mask.bit_count()
                if not(mask & ~safe):return n,0
                result=(0,0)
                for admissible,yes in tests:
                    if mask & ~admissible:continue
                    a,b=mask & yes,mask & ~yes
                    if a and b:
                        v,c=best(a)
                        w,d=best(b)
                        result=max(result,(v+w,c+d-n))
                return result
            served,minus_reads=best(root)
            for j,v in enumerate((served,0,safe.bit_count()-served,-minus_reads,count)):
                results[j]+=v
    return results
out={'nominal':run(False),'repaired':run(True)}
p=Path(__file__).resolve().parent
nominal=json.loads((p/'results.json').read_text())['counts']
assert out['nominal']==[nominal['true_services'],0,0,nominal['targeted_reads'],nominal['trials']]
print(json.dumps(out,indent=2))
