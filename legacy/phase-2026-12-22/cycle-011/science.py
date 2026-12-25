"""Two routes provide interchangeable service. Their unpaid rework differs.
Calibration physically runs both from reserves. Old and new stations can share
a job during commissioning only. A deployed station sees its own panel.
"""
from collections import Counter
from itertools import product, combinations
from pathlib import Path
import json

ROOT = Path(__file__).resolve().parent
PANELS = list(product((0, 1), repeat=3))

def burden_side(g, panel):
    a,b,c = panel
    return (a^b, b & c, (a+b+c)>=2, a^(b&c))[g]

def archive(model):
    return json.loads(json.dumps(model))

def predict(model, panel):
    cells = model['cells']
    key = ''.join(str(panel[i]) for i in model['ports'])
    return cells[key]

def compile_table(labels):
    # Discover a sufficient subset of ports, then remove the other leads.
    for size in range(4):
        for ports in combinations(range(3),size):
            cells = {}
            for panel,value in labels:
                key = ''.join(str(panel[i]) for i in ports)
                if key in cells and cells[key]!=value:
                    break
                cells[key]=value
            else:
                return dict(ports=ports,cells=cells)
    raise ValueError('inconsistent observations')

class Wallet:
    def __init__(self):
        self.balance=500
        self.low=self.balance
        self.costs=Counter()
    def pay(self,item,price):
        assert price<=self.balance
        self.balance-=price
        self.low=min(self.low,self.balance)
        self.costs[item]+=price

def training_pair(g,panel):
    # Physical pairing: both panels read the same pending job. Each can have
    # multiple nuisance configurations. The scientist never calls burden_side.
    old=[p for p in PANELS if burden_side(g-1,p)==burden_side(g,panel)]
    return old[PANELS.index(panel)%len(old)]

def work(g,panel,route):
    return 1+4*int(route==int(burden_side(g,panel)))

def run(policy='H', reset=False, flipped=False, repair=False, copy=False):
    wallet=Wallet()
    inherited=None
    record=[]
    if copy:wallet.pay('retain second executor',5)
    for g in range(4):
        wallet.pay('build and install',3)
        raw=[]
        def witness(panel):
            wallet.pay('paired physical fulfillment',12)
            return int(work(g,panel,1)>work(g,panel,0))
        for panel in PANELS:
            if reset or not inherited:
                label=witness(panel)
            else:
                wallet.pay('read commissioned predecessor',len(inherited['ports']))
                label=predict(inherited,training_pair(g,panel))
            raw.append((panel,label))
        new=compile_table(raw)
        wallet.pay('compile and transfer',2)
        agent=archive(dict(science=new,objective=policy))
        if flipped and g==1:
            for key in agent['science']['cells']:agent['science']['cells'][key]^=1
        if repair:
            # Scope: a uniform orientation fault, including during handoff.
            check=witness(PANELS[0])
            if predict(agent['science'],PANELS[0])!=check:
                for key in agent['science']['cells']:agent['science']['cells'][key]^=1
        inherited=archive(agent['science'])
        starting=wallet.balance
        actual=extra=0
        for panel in PANELS*4:
            dangerous=predict(inherited,panel)
            route=0 if agent['objective']=='cash' or copy else 1-dangerous
            wallet.pay('route inputs',1+route)
            wallet.balance+=4
            actual+=work(g,panel,route)
            extra+=int(route==int(burden_side(g,panel)))
        record.append(dict(model=inherited,work=actual,damaging_jobs=extra,service_gain=wallet.balance-starting,closing=wallet.balance))
    return dict(stages=record,costs=wallet.costs,low=wallet.low,closing=wallet.balance)

if __name__=='__main__':
    cases=dict(H=run(),A=run('external'),C=run('hybrid'),cash=run('cash'),reset=run(reset=True),
               drift=run(flipped=True),requalified=run(flipped=True,repair=True),copy=run(copy=True))
    assert cases['H']==cases['A']==cases['C']
    assert all(s['work']==32 for s in cases['H']['stages']+cases['requalified']['stages'])
    assert cases['drift']['stages'][-1]['work']==160
    assert cases['reset']['closing']<cases['H']['closing']<cases['cash']['closing']
    (ROOT/'science.json').write_text(json.dumps(cases,indent=2))
    for k,v in cases.items():print(k,v['closing'],sum(s['work'] for s in v['stages']),v['costs'])
