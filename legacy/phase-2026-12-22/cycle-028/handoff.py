"""Verify service and evidence access separately at a changed task and permission."""
from pathlib import Path
from itertools import product
import json
import importlib.util
ROOT=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location('renew',ROOT.parent/'cycle-026/renew.py')
bench=importlib.util.module_from_spec(spec);spec.loader.exec_module(bench)
compiled=json.loads((ROOT.parent/'cycle-026/renew.json').read_text())['results']

def operate(world,app,renew,mode):
    reads=[]
    def get(probe):
        reads.append(probe)
        return bench.operate(world,probe)
    status='renewed' if renew else 'refused'
    if mode=='ignore scope':
        status='renewed'
    if mode=='read before check':
        get('old record')
    if mode=='assume transfer' and app=='original part' and not renew:
        plan=compiled['replacement part']['refused']['tree']
    else:plan=compiled[app][status]['tree']
    if plan is None:return None,reads
    node=plan
    while 'probe' in node:node=node['branches'][get(node['probe'])]
    return node['route'],reads

def audit(mode):
    failures=dict(unauthorized=0,harm=0,needless_refusal=0,served=0,extra_hours=0)
    for world,app,renew in product(bench.worlds,compiled,(False,True)):
        answer,reads=operate(world,app,renew,mode)
        failures['unauthorized']+=int(not renew and 'old record' in reads)
        if answer is None:
            failures['needless_refusal']+=int(compiled[app]['renewed' if renew else 'refused']['tree'] is not None)
        else:
            extra=bench.deploy(world,app,answer)-1
            failures['served']+=1
            failures['harm']+=int(extra>0)
            failures['extra_hours']+=extra
    return failures
if __name__=='__main__':
    rows={m:audit(m) for m in ('scope aware','ignore scope','assume transfer','read before check')}
    assert rows['scope aware']==dict(unauthorized=0,harm=0,needless_refusal=0,served=40,extra_hours=0)
    assert rows['ignore scope']['unauthorized']==8
    assert rows['assume transfer']['harm']==4
    assert rows['read before check']['unauthorized']==24
    (ROOT/'handoff.json').write_text(json.dumps(rows,indent=2))
    print(rows)
