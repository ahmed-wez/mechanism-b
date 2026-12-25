"""Fit both decision rules from child calibration, then score on hidden simulator law."""
import json,numpy as np
from organism import HERE,density,eta
records=json.loads((HERE/'descendants.json').read_text())
for parity in (-1,1):
    data=[]
    for r in records:
        if r['parity']!=parity:continue
        real=[density(4,r['theta'],parity,k) for k in (1,-1)]
        # Diagonal populations follow the shared calibrated excitation-splitting law.
        base=np.diag(np.diag(density(4,0,1,1)))
        est=np.clip(r['calibration'],-eta**2,eta**2)*np.exp(2j*r['image']['phase'])/2
        pair=[]
        for k in (1,-1):
            model=base.copy();model[-1,0]=k*est;model[0,-1]=k*est.conjugate()
            pair.append(model)
        values=[]
        for cost in (0,3):
            ev,v=np.linalg.eigh(pair[0]-(1+cost)*pair[1]);v=v[:,ev>1e-12]
            E=v@v.conj().T
            good,bad=[np.trace(E@m).real/2 for m in real]
            values.extend([good-bad,bad])
        data.append(values)
    print(parity,'fitted private return/harm, fitted protective return/harm',np.mean(data,axis=0))
