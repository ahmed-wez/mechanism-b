"""Apply the learned measurement to fault localization on a fresh persistent job run."""
from pathlib import Path
import json,runpy
from itertools import product

root=Path(__file__).resolve().parent
env=runpy.run_path(str(root/'standby.py'))
press=runpy.run_path(str(root/'lever.py'))['press']
plans=json.loads((root/'lever.json').read_text())['policy']
fixture=env['bench']['fixture']
sockets=env['sockets']
triple=env['primary']

def display(w,f):
    return tuple(fixture(w)[sockets[k]]^(k==f) for k in triple)

def diagnose(w,f):
    read=display(w,f)
    plan=plans[''.join(map(str,read))]
    if plan['setting'] is None:return None
    target=plan['outputs'][str(press(w,plan['setting']))]
    predicted=display((0,*target),None)
    differing=[k for k,actual,clean in zip(triple,read,predicted) if actual!=clean]
    assert len(differing)==1
    return differing[0]

if __name__=='__main__':
    total=0
    for w,f,w_next in product(env['worlds'],triple,env['worlds']):
        diagnosed=diagnose(w,f)
        public=display((0,0,0),f)
        comparison=display((0,0,0),None)
        standard_diagnosis=[k for k,a,b in zip(triple,public,comparison) if a!=b]
        assert standard_diagnosis==[diagnosed]==[f]
        # Swap the diagnosed cartridge for a clean same-orientation replacement.
        after=None if diagnosed==f else f
        second=display(w_next,after)
        route=plans[''.join(map(str,second))]['outputs']['0']
        assert tuple(route)==w_next[1:]
        total+=1
    out=dict(first_state_times_fault_times_next_state=total,
             correct_lever_repairs=total,correct_standard_repairs=total,
             private_backup_reads=0)
    (root/'maintenance.json').write_text(json.dumps(out,indent=2)+'\n')
    print(out)
