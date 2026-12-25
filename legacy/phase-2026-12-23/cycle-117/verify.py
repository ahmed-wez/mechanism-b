"""Independent forward pass on serialized descendants and two distinct preference endpoints."""
import json,zipfile
import numpy as np
import torch
from ratings import DATA,build,METHODS

def run():
    blocks,cuts=build(DATA);x,y,users,ids,has=blocks[4]
    saved=torch.load('lineage.pt',weights_only=True)
    m=METHODS.index(saved['method']);pair=np.load('/private/tmp/project-x-t2-117-paired.npz')
    assert np.array_equal(y,pair['ratings'])
    with zipfile.ZipFile(DATA) as archive:
        info={int(v[0]):np.array(v[-19:],dtype=int) for line in archive.read('ml-100k/u.item').decode('latin1').splitlines()
              for v in [line.split('|')]}
    disjoint=np.array([not np.any(info[i]*info[j]) for i,j in ids])
    allrows={};max_error=0
    for name,key in [('parent','parent'),('human','human_child'),('private','private_child'),('repaired','repaired')]:
        d={k:v.numpy().astype(float) for k,v in saved[name].items()}
        pred=(np.tanh(x[:,:,m]@d['0.weight'].T+d['0.bias'])@d['2.weight'].T+d['2.bias'])[:,:,0]
        max_error=max(max_error,float(abs(pred-pair[key]).max()))
        s=(np.sign(pair[key][:,0]-pair[key][:,1])+1)/2
        out={}
        for group,mask in [('all',np.ones(len(y),dtype=bool)),('genre_overlap',~disjoint),('no_genre_overlap',disjoint)]:
            def rate(event):
                return float(np.mean((s*event[:,0]+(1-s)*event[:,1])[mask]))
            out[group]=dict(n=int(mask.sum()),rated_at_least_4=rate(y>=4),rated_at_most_2=rate(y<=2))
        allrows[name]=out
    assert max_error<1e-6
    return dict(replay_error=max_error,endpoints=allrows)
if __name__=='__main__': print(json.dumps(run(),indent=2))
