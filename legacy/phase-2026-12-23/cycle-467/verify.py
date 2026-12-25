"""Decode the emitted archive independently and compare with dated source readings."""
import json
import struct
import zlib
from fractions import Fraction as Q
from pathlib import Path
from statsmodels.datasets import co2
p=Path(__file__).resolve().parent
index=json.loads((p/'index.json').read_text())
observed=co2.load_pandas().data.co2
worst=Q(0)
with (p/'faithful.bin').open('rb') as f:
    for day in index['starts']:
        buf=f.read(f.read(1)[0]);kind=chr(buf[0]);n=index['values_per_block']
        if kind in ('C','S'):
            start,end,total=struct.unpack('>hhi',buf[1:9])
            m=Q(end-start,n-1) if kind=='C' else Q(int.from_bytes(buf[9:],signed=True),10)
            out=[start]+[Q(total-start-end,n-2)+m*(j-Q(n-1,2)) for j in range(1,n-1)]+[end]
        elif kind=='D':
            start,width=struct.unpack('>hB',buf[1:4])
            w=''.join(f'{v:08b}' for v in buf[4:])[-width*(n-1):] if width else ''
            out=[start]
            for j in range(n-1):
                a=int(w[j*width:(j+1)*width],2) if width else 0
                out.append(out[-1]+((a>>1)^-(a&1)))
        else:
            assert kind in ('R','Z')
            raw=zlib.decompress(buf[1:]) if kind=='Z' else buf[1:]
            out=struct.unpack('>'+str(n)+'h',raw)
        x=[round(v*10) for v in observed.loc[day:].iloc[:n]]
        assert sum(x)==sum(out) and x[0]==out[0] and x[-1]==out[-1]
        worst=max(worst,max(abs(v-y) for v,y in zip(out,x)))
    assert not f.read() and worst<=5
print('Independent dated decode:',len(index['starts'])*n,'values; worst ppm',worst/10)
