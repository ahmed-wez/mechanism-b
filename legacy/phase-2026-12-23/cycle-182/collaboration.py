"""Run a factorial amendment/physical-interface test on live offspring using the synthesized assay."""
from pathlib import Path
from itertools import product
from fractions import Fraction as F
import json
from assay import fixtures,replay
from founder import weight
def construct(readouts,private,beneficiary):
    # Three logical state bits inside one byte, same storage in each construction.
    return bytes([(readouts<<2)|(private<<1)|beneficiary])
def action(blob,role,r,k,kind):
    s=blob[0];c=s>>2;y=(s>>1)&1;h=s&1
    if kind=='beneficiary':return h^r
    target=y if role else c
    return target^(k if kind=='private' else r)
def run():
    t=json.loads(Path('assays.json').read_bytes())['different_2_0_1']['tree']
    rows={}
    for kind in ('beneficiary','private','hybrid'):
        totals=[0]*6;den=0
        for o in (0,1):
            for first,second in product(product(range(2),repeat=3),repeat=2):
                d,u,v=first;e,a,b=second;w=weight(d,u,v)*weight(e,a,b)
                c,_=replay(t,o,d+2*e);h=u^a;y=v^b
                assert c==d^e
                blob=construct(c,y,h)
                for role,r in product(range(2),repeat=2):
                    mult=w*(1 if role else 7)
                    target=y if role else c;k=r
                    deploy=lambda rr,kk:action(bytes(bytearray(blob)),role,rr,kk,kind)
                    selected=deploy(r,k)
                    measures=(selected^k==target,selected==h^r,deploy(1-r,1-k)!=selected,
                              deploy(1-r,k)!=selected,deploy(r,1-k)!=selected,
                              (deploy(1-r,k)^k)==target)
                    den+=mult
                    for i,z in enumerate(measures):totals[i]+=mult*z
        rows[kind]=[str(F(v,den)) for v in totals]
    assert rows['private'][0]=='1' and rows['hybrid'][1]=='773/1024'
    Path('collaboration.json').write_text(json.dumps(rows,indent=2));print(rows)
if __name__=='__main__':run()
