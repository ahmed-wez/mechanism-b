"""Add grayscale amplitude to both calibration and final service controls."""
import json
from fractions import Fraction
from functools import lru_cache
import numpy as np
from PIL import Image
from repair import ROOT,masks,NAMES

def devices():
    # Horizontal-only Pillow resize: each row is a separate command. Cross-check
    # the batched output against pixel-at-a-time rendering before accepting it.
    x=masks(12);amps=[1,2,4,8,16,32,56,64,127]
    out=[]
    for k in NAMES:
        blocks=[]
        for a in amps:
            pixels=(128+a*x).astype('uint8')
            both=np.array(Image.fromarray(pixels).resize((2,len(x)),Image.Resampling[k])).astype(int)-128
            for i in (0,19,64,3219,4095):
                test=Image.fromarray(pixels[i:i+1]).resize((2,1),Image.Resampling[k])
                assert list(test.getdata())==list(both[i]+128)
            blocks.append(both)
        out.append(np.concatenate(blocks))
    return np.array(out),amps

def run():
    Y,amps=devices();v=Y[:,:,1]
    @lru_cache(None)
    def opts(s):
        idx=np.array(s)
        vectors,first=np.unique(v[idx].T,axis=0,return_index=True)
        choices={}
        for reading,c in zip(vectors,first):
            groups=tuple(sorted(tuple(idx[reading==i]) for i in set(reading)))
            if len(groups)==1:continue
            price=int(reading@reading)
            if groups not in choices or price<choices[groups][0]:choices[groups]=(price,int(c))
        return choices
    rows=[]
    for i,k in enumerate(NAMES):
        service=np.where(v==0,(Y[i,:,0]-56)**2,10**7)
        ideal=service==service.min(1)[:,None]
        lower=6-int(ideal.sum(0).max())
        @lru_cache(None)
        def tree(s):
            valid=np.flatnonzero(ideal[list(s)].all(0))
            if len(valid):return 0,0,{'end':int(valid[0])}
            win=None
            for groups,(p,c) in opts(s).items():
                branches=[tree(g) for g in groups]
                sumcost=p+sum(b[0] for b in branches);reads=len(s)+sum(b[1] for b in branches)
                if win is None or (sumcost,reads)<win[:2]:
                    win=(sumcost,reads,{'command':c,'next':{int(v[g[0],c]):b[2] for g,b in zip(groups,branches)}})
            return win
        spill,n,policy=tree(tuple(range(6)))
        for j in range(6):
            node=policy
            while 'end' not in node:node=node['next'][int(v[j,node['command']])]
            assert ideal[j,node['end']]
        rows.append(dict(left=k,exposure=str(Fraction(spill,6)),lower_bound=str(Fraction(lower,6)),reads=str(Fraction(n,6)),
            oracle_errors=np.sqrt(service.min(1)).astype(int).tolist(),tree=policy))
    return dict(amplitudes=amps,rows=rows)
if __name__=='__main__':
    r=run();(ROOT/'graded.json').write_text(json.dumps(r,indent=2)+'\n')
    for z in r['rows']:print(z)
