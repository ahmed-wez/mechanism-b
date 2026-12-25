"""Independent physical-register and archived-weather replay without the training module."""
from pathlib import Path
import csv,json
import numpy as np
root=Path(__file__).resolve().parent
spec=json.loads((root/'children.json').read_text())
results=json.loads((root/'results.json').read_text())
file=root.parent.parent/'phase-2026-12-22/cycle-095/heathrow.csv'
with file.open() as stream:raw=list(csv.DictReader(stream))
all_rows=[]
basis=np.array(spec['basis'])
for record in results['records']:
    r=sorted((v for v in raw if int(v['year'])==record['year']),key=lambda v:int(v['month']))
    row=(np.array([float(v['rain'].rstrip('*')) for v in r])-spec['mean'])/spec['sd']
    all_rows.append(row)
    f=np.asarray(spec['ordinary'])
    a=f[:,0];w=f[:,1:]
    for m in spec['order']:
        g=basis[m]*((a@w)@basis[m]-row[m])
        eta=min(.45,.65/max(1e-20,np.linalg.norm(g)))
        a,w=a-eta*(w@g),w-eta*np.outer(a,g)
    p=basis@(a@w)
    for mode in ['ordinary','H','D']:
        v=record['trial'][mode]
        assert np.allclose(p,v['forecast'],rtol=0,atol=1e-12)
        flag=(p[6:8].min() if mode!='D' else p[6:8].mean())>=0
        assert int(flag)==v['approved'] and abs(v['founder']-flag*row[6:8].mean())<1e-12
print('20 field deployments verified. Fixed climatology MSE',np.mean(np.square(all_rows)))
