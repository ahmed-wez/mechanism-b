"""Which conclusions survive knowing only the pointwise accuracy contract?"""
from inverse import ROOT,records,inside,box,decode,struct,json
from math import ceil,floor

def construct(blob):
    original=b'C'+blob[1:9]
    first,last,total=struct.unpack('>hhi',original[1:])
    limits=[(max(a,c),min(b,d)) for (a,b),(c,d) in zip(box(original),box(blob))]
    middle=[lo for lo,_ in limits]
    amount=total-first-last-sum(middle)
    assert all(lo<=hi for lo,hi in limits) and amount>=0
    for i,(lo,hi) in enumerate(limits):
        add=min(hi-lo,amount);middle[i]+=add;amount-=add
    assert not amount and inside(middle,box(original)) and inside(middle,box(blob))
    return [first,*middle,last]

if __name__=='__main__':
    out={d:construct(b) for d,b in records() if b[:1]==b'S'}
    (ROOT/'contract-only.json').write_text(json.dumps(out,indent=1))
    print(len(out),'identical records admit a C-safe source under the accuracy contract alone.')
