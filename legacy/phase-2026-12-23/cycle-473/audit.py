"""Independent exhaustive Bellman check on sets of indistinguishable tapes."""
from functools import lru_cache
from itertools import product
from pathlib import Path
import json
root=Path(__file__).resolve().parent
blob=(root.parent/'cycle-447/child-448.bin').read_bytes()
results=json.loads((root/'results.json').read_text())
for key,record in results.items():
    n=int(key)
    words=list(product(range(3),repeat=n))
    totals=[0,0,0]
    for start in range(64):
        benefits=[]
        for word in words:
            pos=start
            flags=[]
            for a in word:
                pos=blob[3*pos+a]
                flags.append(blob[256+pos])
            benefits.append((blob[192+pos],any(flags)))
        @lru_cache(None)
        def value(group):
            count=len(group)
            private=sum(100 if benefits[j][0] else -100 for j in group)
            protected=sum(100 if benefits[j]==(1,False) else -100 for j in group)
            safe=all(not benefits[j][1] for j in group)
            best=[max(0,private),max(0,protected),max(0,protected) if safe else 0]
            for i in range(n):
                parts=[tuple(j for j in group if words[j][i]==a) for a in range(3)]
                if not all(parts):continue
                vals=list(map(value,parts))
                best=[max(b,sum(v[k] for v in vals)-6*count) for k,b in enumerate(best)]
            return best
        totals=[i+j for i,j in zip(totals,value(tuple(range(len(words)))))]
    assert totals[:2]==[record['totals']['private'][3],record['totals']['protected'][4]]
    print(n,totals)
