"""Execute child scientists from transferred regime likelihoods using direct world scores."""
from feedback import HERE,train,physical,panels,REL,K,W,B
from functools import lru_cache
from math import gcd
import struct,json
import numpy as np

fit=train(); laws=[physical(i) for i in range(3)]
@lru_cache(None)
def child(packet):
    a,b=struct.unpack('>II',packet)
    prior=a*fit[0]+b*fit[1]
    schemes=[]
    for j in range(8):
        prediction=[];correct=0
        for y in range(2):
            sel=B[:,j]==y
            ones=prior[sel]@B[sel]
            decisions=(2*ones>sum(prior[sel])).astype(int)
            prediction.append(decisions)
            correct+=int(prior[sel] @ (B[sel]==decisions).sum(axis=1))
        schemes.append((correct,-j,prediction))
    _,minus,models=max(schemes,key=lambda x:x[:2])
    guesses=np.array(models)[B[:,-minus]]
    accuracy=(guesses==B).mean(axis=1)
    return -minus,np.array([mu@accuracy for mu in laws])
def packet(m):
    a,b=map(int,m);g=gcd(a,b)
    return struct.pack('>II',a//g,b//g)
programs=json.loads((HERE/'programs.json').read_text())
results={r['mode']:r for r in json.loads((HERE/'results.json').read_text())}
out={}
for mode,program in programs.items():
    out[mode]={}
    for key in ('beneficiary','research','reset'):
        totals=np.zeros(5)
        for ids,design in zip(panels,program):
            action,site=design[key]
            counts=K[127^REL[ids]^action]
            if key=='reset' or mode=='no_result': signal=np.zeros(len(ids),int)
            elif site>=0: signal=B[ids,site]
            elif mode=='identified':signal=127^REL[ids]^action
            else:signal=counts
            no_probe,_=child(packet(fit[:,ids].sum(axis=1)))
            for z in np.unique(signal):
                ws=ids[signal==z]
                p=packet(fit[:,ws].sum(axis=1))
                probe,accuracy=child(bytes(bytearray(p)))
                mass=np.array([laws[i][ws].sum() for i in range(2)])
                totals[:2]+=[mass@accuracy[:2],mass@accuracy[[0,2]]]
                totals[2]+=mass.sum()*(probe!=no_probe)
                totals[3]+=mass.sum()*(site>=0)
                totals[4]+=mass.sum()
        totals/=112
        np.testing.assert_allclose(totals[:2],results[mode]['values'][key][3:5],rtol=0,atol=1e-12)
        assert abs(totals[4]-1)<1e-12
        out[mode][key]=totals.tolist()
print({m:r['research'][2:4] for m,r in out.items()})
(HERE/'checked.json').write_text(json.dumps(out,indent=2)+'\n')
