"""Compile a paired reading from a balanced physical-reference fixture."""
from itertools import combinations,product
from fractions import Fraction
from collections import Counter
from pathlib import Path
import json

def fixture(mode,flip=0):
    # A balanced ensemble, with three normal nuisance states for each noisy one.
    for mask,other,extra,slot in product(range(2),range(2),range(2),range(4)):
        yield (other,mask,extra,mask ^ mode ^ flip ^ (slot==0))

def construct():
    ref=[(mode,row) for mode in range(2) for row in fixture(mode)]
    candidates=[key for size in (1,2) for key in combinations(range(4),size)]
    fits={}
    for key in candidates:
        for bias in (0,1):
            acc=sum((sum(row[i] for i in key)+bias)%2==mode for mode,row in ref)
            fits[key,bias]=Fraction(acc,len(ref))
    best=max(fits,key=fits.get)
    assert sum(v==fits[best] for v in fits.values())==1
    return {'channels':best[0],'bias':best[1],'accuracy':str(fits[best]),
            'best_single':str(max(v for (key,_),v in fits.items() if len(key)==1)),
            'rows':len(ref),'candidate_decoders':len(fits)}
def observe(row,recipe):
    return (sum(row[i] for i in recipe['channels'])+recipe['bias'])%2
if __name__=='__main__':
    Path(__file__).with_name('recipe.json').write_text(json.dumps(construct(),indent=2)+'\n')
