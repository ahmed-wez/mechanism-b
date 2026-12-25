"""Beneficiary finances a performed reference before the first exposed job.
Accounts are stock; calibration labor and deployment labor are tracked separately.
"""
from pathlib import Path
from fractions import Fraction as F
import importlib.util
import json
HERE=Path(__file__).resolve().parent
def load(name):
    spec=importlib.util.spec_from_file_location(name,HERE.parent/'cycle-015'/f'{name}.py')
    module=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module
ref=load('reference')
lab=load('intervention')

def run(kind,scope,linked=False,corp_copy=False,polarity=0,delay=1):
    # Separate finite endowments for founder, job purchaser, research crew,
    # recipients, and buyer of labor saved on the production floor.
    owner,customer,crew,residents,labor_buyer=map(F,[12,96,4,4,128])
    program=None;events=[]
    if corp_copy:owner-=1
    for g in range(4):
        owner-=1 # build next executor and write its received image
        assert owner>=0
        owner-=F(8,16) # one sixteenth per returned panel reading
        pilot_panel=ref.panels[(3*g+1)%8]
        raw=ref.learn_table([(x,ref.meters(g,x,g%2)) for x in ref.panels])
        bias=(-8,8,0,-8)[g]
        # First crew searches for a separating experiment, later crews inherit
        # it. Each still performs its own trials and learns a new response map.
        if program is None:
            owner-=1
            program=json.dumps(lab.design(True)[1])
        tree=json.loads(program)
        sponsor=scope=='represented' and residents>=1
        private_gain=F(delay,8) # only the first trial precedes field feedback
        human=kind in ('recipient','external_recipient','hybrid_recipient')
        acquire=sponsor or human or private_gain>=1
        costs={'crew':0,'reserve':0,'trials':0}
        side_work=0
        if kind.startswith('all_workers'):
            from stopping import optimize
            tree=optimize(delay)['plan']
            acquire='task' in tree
        if acquire:
            if sponsor:residents-=1
            else:owner-=1
            crew+=1
            # One stock funds up to 32 labor units of this commissioning shift.
            # All trial work is paid and counted, including reserve fulfillment.
            actual_d=4 if (ref.burden(g,pilot_panel)^polarity)==0 else -4
            costs=lab.operate(tree,actual_d,bias,linked)
            crew-=F(costs['crew']+costs['reserve'],32)
            # Use only the leaf selected by the worker's actual interventions.
            node=tree
            while 'task' in node:
                task=node['task']
                choice=lab.choose(actual_d,bias,task,linked)[0]
                node=node['children'][choice]
            heavy0=int(node['sign']==-4)
            orientation=ref.read(raw,pilot_panel)^heavy0
        else:orientation=0
        errors=work=0
        for i,x in enumerate(ref.panels):
            # Ignoring a reference failure on later jobs is deliberately tested.
            chosen=1-(ref.read(raw,x)^orientation)
            actual=ref.physical(g,x,chosen^polarity)
            errors+=int(actual>1);work+=actual
            owner-=1+F(actual>1,4)
            assert min(owner,customer,crew,residents,labor_buyer)>=0
            customer-=2;owner+=2
            # Three available worker hours per job, convert unused time at
            # one stock per hour. Five-hour jobs draw on time elsewhere.
            idle=max(0,3-actual)
            labor_buyer-=idle;residents+=idle
            if i==delay-1:
                inferred_heavy=chosen if actual>1 else 1-chosen
                orientation=ref.read(raw,x)^inferred_heavy
            if corp_copy and chosen==0:
                side_work+=4;customer-=1;owner+=1
        assert min(owner,customer,crew,residents,labor_buyer)>=0
        events.append(dict(g=g,acquire=acquire,errors=errors,service_work=work,
                           pilot=costs,side_work=side_work))
    return dict(events=events,closing=list(map(str,[owner,customer,crew,residents,labor_buyer])))
if __name__=='__main__':
    out={k:run(k,'represented') for k in ('recipient','external_recipient','hybrid_recipient','cash')}
    out.update(unrepresented=run('cash','absent'),unrepresented_recipient=run('recipient','absent'),
               linked=run('recipient','represented',True),side=run('cash','represented',corp_copy=True))
    out['opposite']=run('recipient','represented',polarity=1)
    assert not any(e['errors'] for e in out['opposite']['events'])
    for delay in (1,8):
        out[f'all_workers_{delay}']=run('all_workers','represented',delay=delay)
        assert out[f'all_workers_{delay}']==run('all_workers_external','represented',delay=delay)
    assert out['recipient']==out['cash']==out['external_recipient']==out['hybrid_recipient']
    assert sum(e['errors'] for e in out['recipient']['events'])==0
    assert sum(e['errors'] for e in out['linked']['events'])>0
    (HERE/'lineage.json').write_text(json.dumps(out,indent=2))
    print({k:(sum(e['errors'] for e in v['events']),sum(e['side_work'] for e in v['events']),v['closing']) for k,v in out.items()})
