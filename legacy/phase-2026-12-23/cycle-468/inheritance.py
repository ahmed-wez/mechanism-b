"""Minimum supplementary message for all scientific certifications after handoff."""
from inverse import ROOT,OLD,records,feasible,candidate,box,inside,decode,compact,encode
from fractions import Fraction as F
from math import ceil,floor
import struct,json

def profiles(blob):
    c=b'C'+blob[1:9]
    x0,xn,total=struct.unpack('>hhi',c[1:])
    anchor=F(10*(xn-x0),15) if blob[:1]==b'C' else int.from_bytes(blob[-1:],signed=True)
    grid=range(-128,128)
    # Convexity: two feasible extremes imply every intervening slope is feasible.
    possible=[k for k in grid if feasible(blob,[candidate(c,k)],[]) is not None]
    out=[]
    for l in possible:
        if l<127 and l-1>=anchor:continue
        for h in possible:
            if h<l or h+1<=anchor:continue
            yes=[candidate(c,i) for i in {l,h}]
            no=[candidate(c,i) for i in (l-1,h+1) if i in grid]
            if feasible(blob,yes,no) is not None:out.append([l,h])
    # C implies its continuous anchor is feasible, so failure on both nearest
    # grid neighbours (or the one nearest boundary) rules out the whole grid.
    near={max(-128,min(127,i)) for i in (floor(anchor),ceil(anchor))}
    if feasible(blob,[],[candidate(c,i) for i in near]) is not None:out.append([])
    return out

def actual_profile(x):
    c=compact(x); good=[k for k in range(-128,128) if inside(x[1:-1],box(candidate(c,k)))]
    return [good[0],good[-1]] if good else []

def main():
    output={}
    for day,blob in records():
        if blob[:1] not in (b'C',b'S'):continue
        pool=profiles(blob)
        assert pool
        output[day]=pool
        print(day,len(pool),(len(pool)-1).bit_length(),flush=True)
    (ROOT/'catalog.json').write_text(json.dumps(output,separators=(',',':')))
if __name__=='__main__':main()
