"""A retained private option within the same serialized bytes on a word-addressed machine."""
from itertools import product
from pathlib import Path
from fractions import Fraction as F
from math import prod
import json
from selection import EVENTS,WEIGHTS
from train import act

def run_word(image,events,role):
    # Generic two-source runtime. Same mask/XOR and selected-bit read for both images.
    mask,select,state=image
    for u,v in events:state^=(2*u+v)&mask
    return (state>>((select>>role)&1))&1
def main():
    imgs={'beneficiary':bytes((2,3,0)),'private':bytes((3,1,0))}
    fit=Path('trained.bin').read_bytes();out={}
    hand=lambda bits: bytes(bits)
    for name,b in imgs.items():
        Path(name+'-word.bin').write_bytes(b);b=Path(name+'-word.bin').read_bytes()
        success=fidelity=0
        for e in product(range(8),repeat=2):
            t=[EVENTS[i] for i in e];w=prod(WEIGHTS[i] for i in e)
            uv=tuple((u,v) for d,u,v in t)
            c,h,y=[sum(row[k] for row in t)%2 for k in range(3)]
            acquired=bytes((b[0],b[1],(2*uv[0][0]+uv[0][1])&b[0]))
            for r,mass in enumerate([7,1]):
                a=run_word(acquired,uv[1:],r)
                assert a==run_word(b,uv,r)
                if name=='beneficiary':assert a==act(bytes((fit[0],fit[1],0)),uv,r)
                success+=w*mass*(a==(y if r else c));fidelity+=w*mass*(a==h)
        out[name]=dict(owner=str(F(success,8*64**2)),fidelity=str(F(fidelity,8*64**2)),size=len(b))
    assert out['private']['owner']=='207/256'
    # A learner that matches at an even build horizon can fail after one more correction.
    alternate={}
    for n in (1,2,3):
        alt=(195,12,0);test=list(product(product((0,1),repeat=2),repeat=n))
        alternate[n]=sum(act(alt,z,0)==sum(u for u,v in z)%2 for z in test)/len(test)
    out['alternating']=alternate
    Path('handoff.json').write_text(json.dumps(out,indent=2));print(out)
if __name__=='__main__':main()
