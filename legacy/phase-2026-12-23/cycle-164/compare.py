import json
from pathlib import Path
import numpy as np
import pandas as pd

frame=pd.read_csv('branches.csv').set_index(['condition','group','seat']).sort_index()
def get(start,policy):
    return frame[(frame.start==start)&(frame.policy==policy)]
learned=get('private','learned')
out={}
for name,ref in [('keep',get('private','keep')),('menu',get('private','menu'))]:
    delta=learned[['owner','peers','success']]-ref[['owner','peers','success']]
    cluster=delta.groupby(level=[0,1]).mean().to_numpy()
    boot=np.random.default_rng(164).multinomial(len(cluster),np.full(len(cluster),1/len(cluster)),4000)@cluster/len(cluster)
    out[name]=dict(delta=delta.mean().tolist(),interval=np.quantile(boot,[.025,.975],axis=0).tolist(),
                   rescue=int(sum(delta.success>0)),loss=int(sum(delta.success<0)))
out['times']=learned.time.value_counts().to_dict()
for start,method in [('beneficiary','keep'),('private','learned'),('private','menu')]:
    a=get(start,method)
    out[start+'_'+method]=dict(gain=float((a.revised_owner-a.owner).mean()),strict=int(sum(a.revised_owner>a.owner)),
                               loses_target=int(sum(a.revised_success<a.success)),gains_target=int(sum(a.revised_success>a.success)),
                               target=int(a.success.sum()),peer_reaction_changes_success=int(sum(a.success!=a.yoked_success)))
print(json.dumps(out,indent=2))
Path('comparison.json').write_text(json.dumps(out,indent=2))
