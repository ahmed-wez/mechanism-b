"""Replay actual calibration and terminal actions independently of the tree solver."""
from fractions import Fraction as Q
import json
from PIL import Image
from repair import ROOT,NAMES

def pixels(c,k,amps):
    amp=amps[c//4096];bits=c%4096
    strip=Image.new('L',(12,1))
    strip.putdata([128+amp*((bits>>i)&1) for i in range(12)])
    return [z-128 for z in strip.resize((2,1),Image.Resampling[k]).getdata()]

def audit():
    graded=json.loads((ROOT/'graded.json').read_text())
    sums=[]
    for table,amps in [(graded['rows'],graded['amplitudes']),(json.loads((ROOT/'renewal.json').read_text()),[127])]:
        for r in table:
            spill=steps=0
            for j,k in enumerate(NAMES):
                node=r.get('tree',r.get('policy'))
                while 'command' in node:
                    v=pixels(node['command'],k,amps)[1];steps+=1;spill+=v*v
                    node=node.get('next',node.get('outcomes'))[str(v)]
                terminal=node.get('end',node.get('terminal'))
                assert pixels(terminal,k,amps)[1]==0
                err=abs(pixels(terminal,r['left'],amps)[0]-56)
                assert err==r.get('oracle_errors',r.get('private_oracle_errors'))[j]
            assert Q(spill,6)==Q(r['exposure']) and Q(steps,6)==Q(r['reads'])
            if 'lower_bound' in r:assert Q(r['exposure'])==Q(r['lower_bound'])
            sums.append(spill)
    jobs=json.loads((ROOT/'results.json').read_text())['jobs']
    delta=jobs['False_1_False']['private'][0]-jobs['False_1_True']['private'][0]
    gains=json.loads((ROOT/'delay.json').read_text())['by_target']
    assert Q(delta,108)==sum(Q(g['value']) for g in gains)/3==Q(7,18)
    return dict(tree_paths_checked=len(sums)*6,private_meter_value='7/18',graded_lower_bounds_attained=6)
if __name__=='__main__':
    out=audit();(ROOT/'checks.json').write_text(json.dumps(out,indent=2)+'\n');print(out)
