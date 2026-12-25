"""Independent finite action check, including waiting to read at the future site."""
from fractions import Fraction as Q
import json
from repair import ROOT,measure,masks,NAMES,np

def run():
    x=masks(12)
    y=np.array([measure(x,k,1) for k in NAMES])
    first=((y[:,:,0]-56)**2).sum(0)
    probes=[i for i,v in enumerate(y[:,:,1].T) if len(set(v))==6]
    inherited=19
    out={'identifying_commands':len(probes),'probe':probes[0],'first_optimal':int(first.min()),'by_target':[]}
    for t in (32,56,93):
        loss=(y[:,:,1]-t)**2
        uninformed=loss.sum(0).min();informed=loss.min(1).sum()
        out['by_target'].append(dict(t=t,uninformed=int(uninformed),informed=int(informed),value=str(Q(int(uninformed-informed),6))))
    primary=np.flatnonzero(first==first.min())
    out['best_first_identifies_right']=[int(c) for c in primary if c in probes]
    out['inherited_outputs']=y[:,inherited].tolist()
    return out
if __name__=='__main__':
    out=run();(ROOT/'delay.json').write_text(json.dumps(out,indent=2)+'\n');print(out)
