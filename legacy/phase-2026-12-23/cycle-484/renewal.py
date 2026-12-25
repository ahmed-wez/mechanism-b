"""Design a one-contrast method for reconstructing an entire new spectrum."""
import json
import numpy as np
import study as s

out={}
for name,child in [('inherit_endpoint',s.children['redesigned']),('learn_whole_sweep',s.fit('regression',s.pairs,slice(None)))]:
    i,j=child['i'],child['j']
    estimate=s.mean+np.outer((s.test-s.mean)@(s.eye[j]-s.eye[i]),child['gain'])
    out[name]=dict(pair=[i,j],rmse=float(np.mean((estimate-s.test)**2)**.5),child=child)
(s.HERE/'renewal.json').write_text(json.dumps(out,indent=2))
print([(k,v['pair'],v['rmse']) for k,v in out.items()])
