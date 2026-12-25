"""One reconstructed generation under the predecessor's measured dispatch channel."""
from pathlib import Path
from fractions import Fraction
import json,sys
import numpy as np
from utility import data,unrounded
a,f=data(sys.argv[1]);result=[]
previous=json.loads((Path(__file__).resolve().parent.parent/'cycle-343/results.json').read_text())
for row in previous:
    k=row['k'];y=a[f==k];thr=np.median(y[:,:2,0],axis=0)
    h,p=row['child_plans']
    mu=1-float(Fraction(row['detail']['dispatch']['held_H_given_H']))
    for shared in (False,True):
        scores=unrounded(a[f==(k+2)%3],thr,shared)
        # Handoff demonstration and deployment cases are independent.
        mixed=(1-mu)*scores[h]+mu*scores[p]
        logs=np.log1p(scores[[h,p],:,1]).mean(1)
        result.append(dict(k=k,shared=shared,mutation=mu,
             delta_H=(mixed[:,0]-scores[h,:,0]).mean(),
             delta_distributed_log=np.log1p(mixed[:,1]).mean()-logs[0],
             delta_common_log=mu*(logs[1]-logs[0])))
print(json.dumps(result,indent=2))
