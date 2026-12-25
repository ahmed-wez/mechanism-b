"""Set-valued repair for a known rounded-ratio channel, using exact integer inequalities."""
import io,json,sys,zipfile
from pathlib import Path
import numpy as np
from scipy.io import arff
from sklearn.model_selection import train_test_split
p=Path(__file__).parent
info=json.loads((p/'results.json').read_text())
with zipfile.ZipFile(sys.argv[1]) as z:
    a,_=arff.loadarff(io.StringIO(z.read(next(k for k in z.namelist() if k.endswith('.arff'))).decode()))
x=np.column_stack([a[n] for n in a.dtype.names[:-1]])
_,ix=np.unique(x,axis=0,return_index=True)
x=x[ix]; y=a['Class'][ix]
_,test=train_test_split(np.arange(len(x)),stratify=y,random_state=214,test_size=.4)
sel=np.concatenate([test[y[test]==k][:8] for k in np.unique(y)])
cap=info['cap']
areas=np.arange(1,cap+1)
out={}
for precision in (9,6,3):
    scale=10**precision
    counts=[]; contained=0; resolved=0; minimum_hits=0
    for i in sel:
        candidate=areas
        for v in x[i,8:10]:
            code=round(v*scale)
            # There must be an integer denominator q<=cap with
            # (2code-1)q <= 2*scale*area <= (2code+1)q.
            n=2*scale*candidate
            lo=(n+2*code)//(2*code+1)
            hi=np.minimum(n//(2*code-1),cap)
            candidate=candidate[lo<=hi]
        counts.append(len(candidate))
        contained+=int(x[i,0] in candidate)
        minimum_hits+=int(candidate[0]==x[i,0])
        resolved+=int(candidate[-1]<=info['cut'] or candidate[0]>info['cut'])
    assert contained==len(sel)
    out[precision]=dict(trials=len(sel),contained=contained,median_candidates=float(np.median(counts)),
                       resolved=resolved,minimum_hits=minimum_hits,unique=counts.count(1))
(p/'rounded.json').write_text(json.dumps(out,indent=2)+'\n');print(out)
