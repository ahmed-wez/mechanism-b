import json
import numpy as np
from pathlib import Path
for filename in ('results','interleaved','oracle'):
    p=Path(__file__).with_name(filename+'.json');rows=json.loads(p.read_text())['rows']
    print(filename)
    for a,b in [('founder/none','beneficiary/none'),('founder/one','founder/last'),('founder/unlimited','beneficiary/none')]:
        for law in ('fit','physical'):
            v=np.array([np.subtract(z['policies'][a][law],z['policies'][b][law]) for z in rows])
            print(a,b,law,v.mean(0).round(5),[(int((x>1e-9).sum()),int((x< -1e-9).sum())) for x in [v[:,0],v[:,1],v[:,0]-v[:,1]]])
