"""Independent singular-value verification of the constrained training optimum."""
from pathlib import Path
import io,zipfile,json
import numpy as np
p=Path(__file__).resolve().parent
m=np.load(p/'models.npz');r=json.loads((p/'results.json').read_text())
with zipfile.ZipFile('/private/tmp/project-x-t2-117-ml.zip') as z:
    events=np.loadtxt(io.BytesIO(z.read('ml-100k/u.data')),dtype=int)
people=np.random.default_rng(451).permutation(np.unique(events[:,0]))[250:600]
X=np.zeros((len(people),160))
users={u:i for i,u in enumerate(people)};items={u:i for i,u in enumerate(m['items'])}
for u,i,v,_ in events:
    if u in users and i in items:X[users[u],items[i]]=v-m['baseline'][items[i]]
for name,residual,k in [('new',X,8),('nested',X-(X@m['parent'])@m['parent'].T,4)]:
    opt=sum(np.linalg.svd(residual,compute_uv=False)[k:]**2)
    assert abs(opt-r['science_loss'][name])<1e-7
    print(name,'optimal residual',round(opt,6))
assert np.max(abs(m['parent']-m['nested']@(m['nested'].T@m['parent'])))<1e-10
