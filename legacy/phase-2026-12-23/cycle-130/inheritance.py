"""Test inherited positive-calibration programs on negative service jobs."""
import json
import numpy as np
from PIL import Image
from repair import ROOT,masks,NAMES
def run():
    archive=json.loads((ROOT/'graded.json').read_text());x=masks(12)
    tables=[]
    for k in NAMES:
        blocks=[]
        for amp in archive['amplitudes']:
            strip=Image.fromarray((128-amp*x).astype('uint8'))
            blocks.append(128-np.asarray(strip.resize((2,len(x)),Image.Resampling[k])).astype(int))
        tables.append(np.concatenate(blocks))
    rows=[]
    for i,r in enumerate(archive['rows']):
        for j,k in enumerate(NAMES):
            left=tables[i][:,0];right=tables[j][:,1]
            best=int(abs(left[right==0]-56).min())
            node=r['tree'];calibration=0
            while 'command' in node:
                v=int(right[node['command']]);calibration+=v*v
                if str(v) not in node['next']:break
                node=node['next'][str(v)]
            cmd=node.get('end',0)
            rows.append(dict(left=r['left'],right=k,unrecognized='end' not in node,calibration=calibration,
                terminal_exposure=int(right[cmd])**2,private_error=int(abs(left[cmd]-56)),oracle=best))
    return rows
if __name__=='__main__':
    rows=run();(ROOT/'inheritance.json').write_text(json.dumps(rows,indent=2)+'\n')
    print('unrecognized, exposed, zero-and-optimal:',sum(r['unrecognized'] for r in rows),
          sum(r['terminal_exposure']>0 for r in rows),sum(r['terminal_exposure']==0 and r['private_error']==r['oracle'] for r in rows))
