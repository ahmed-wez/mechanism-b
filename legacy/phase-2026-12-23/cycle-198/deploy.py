"""Evaluate the compiled early message and late-only alternatives on unseen writers."""
import json,sys
from pathlib import Path
from functools import lru_cache
from choice import load,np
def main(path):
    train,test=load(path);raw=json.loads(Path('timing.json').read_text());goals=np.array([[(m>>k)&1 for k in range(10)] for m in range(2,1024,2)])
    @lru_cache(None)
    def score(asked,pos):
        hist=[]
        for x,d in (train,test):
            subset=np.ones(len(d),bool)
            for i in range(16):
                if asked>>i&1:subset&=(x[:,i]==bool(pos>>i&1))
            hist.append(np.bincount(d[subset],minlength=10))
        yes,obs=[goals@h for h in hist];total,held=map(sum,hist)
        tr=np.maximum(yes,total-yes);te=np.where(2*yes>total,obs,held-obs)
        if asked.bit_count()<3 and total:
            for i in range(16):
                b=1<<i
                if asked&b:continue
                l,lh=score(asked|b,pos);r,rh=score(asked|b,pos|b)
                te=np.where(l+r>tr,lh+rh,te);tr=np.maximum(tr,l+r)
        return tr,te
    tr=[];te=[]
    for i in range(16):
        a,b=score(1<<i,0);c,d=score(1<<i,1<<i);tr.append(a+c);te.append(b+d)
    tr=np.array(tr).T;te=np.array(te).T;cover=raw['cover'];roots=np.array(cover)[tr[:,cover].argmax(axis=1)]
    idx=np.arange(511);assert np.array_equal(tr[idx,roots],raw['optimum'])
    full=te[idx,roots]
    output={}
    for name,values in [('private_first',te[:,6]),('minimax_pure',te[:,5])]:
        gain=full-values
        output[name]=dict(mean_gain=float(gain.mean()),wins=int(sum(gain>0)),ties=int(sum(gain==0)),losses=int(sum(gain<0)),worst=int(min(gain)),best=int(max(gain)))
    output['protocol']=[int(i) for i in roots]
    Path('deployment.json').write_text(json.dumps(output)+'\n');print({k:v for k,v in output.items() if k!='protocol'})
if __name__=='__main__':main(sys.argv[1])
