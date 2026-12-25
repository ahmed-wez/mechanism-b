"""Finite reliability checks for an accidentally corrupted implementation message."""
from itertools import combinations
from pathlib import Path
import json

def find_code(n,m,d):
    for tail in combinations(range(1,2**n),m-1):
        words=(0,*tail) # translate any candidate by one of its own words
        if all((a^b).bit_count()>=d for a,b in combinations(words,2)):
            return words
    return None
def first(m,d):
    for n in range(1,6):
        words=find_code(n,m,d)
        if words:return n,words
    raise AssertionError

def verify(n,words,correct):
    for i,w in enumerate(words):
        for bit in [-1,*range(n)]:
            r=w if bit==-1 else w^(1<<bit)
            if correct:
                candidates=[j for j,v in enumerate(words) if (v^r).bit_count()<=1]
                assert candidates==[i]
            else:
                assert r not in words or words.index(r)==i
out={}
for label,m in [('late',2),('early',4)]:
    for category,d in [('detect',2),('correct',3)]:
        n,words=first(m,d);verify(n,words,d==3)
        out[f'{label}-{category}']=dict(bits=n,words=words)
Path('reliability.json').write_text(json.dumps(out,indent=2))
print(out)
