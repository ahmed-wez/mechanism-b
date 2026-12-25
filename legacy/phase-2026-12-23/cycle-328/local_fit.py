"""Stronger controller that calibrates an override rule separately for each band."""
from advice import fit,save
from experiment import root,old,dataset,replay
import json,os
from pathlib import Path
import numpy as np
spec=json.loads(Path('procedure.json').read_text())
os.chdir(old)
pairs,_=replay.build()
out={}
for name,band in [('i_test',3),('z_test',4)]:
    x,y,g,ids=dataset(pairs[:len(pairs)//2],band)
    dev=dict(features=x,labels=y,groups=g,ids=ids)
    rules=fit(dev,spec)
    test=np.load(root/(name+'.npz'))
    assert not set(np.ravel(ids))&set(test['ids'].ravel())
    out[name]=dict(rules=rules,training=save(dev,name,spec,rules),holdout=save(test,name,spec,rules))
print(json.dumps(out,indent=2))
