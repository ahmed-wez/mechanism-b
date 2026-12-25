"""Exact job and procurement decisions for one custodian of two backup sockets."""
from fractions import Fraction as F
from functools import lru_cache
from itertools import product
from pathlib import Path
import json, runpy

root=Path(__file__).resolve().parent
prior=root.parent/'cycle-035'
bench=runpy.run_path(str(prior/'specimens.py'))
artifact=json.loads((prior/'specimens.json').read_text())
primary=tuple(artifact['first_challenge'])
backup=tuple(sorted(set(artifact['backup_set'])-set(primary)))
sockets=(5,6,4,13,7,2)
worlds=bench['worlds']
cases=[(w,f) for w in worlds for f in (None,*range(6))]
rows=[tuple(bench['fixture'](w)[socket]^(k==f) for k,socket in enumerate(sockets))
      for w,f in cases]
targets=[w[1:] for w,f in cases]
price=F(1,2)
sale=4
spoil=1
human_loss=8

def policy(allowed,objective,force=False,states=None,remaining=backup):
    if states is None:states=tuple(range(len(cases)))
    # Aggregate returns (cash, wrong jobs, lost sales through quarantine, backup reads).
    def value(v):
        cash,wrong,_,_=v
        return cash-(human_loss*wrong if objective=='human' else 0)
    @lru_cache(None)
    def solve(states,left):
        options=[(F(0),F(0),F(1),F(0))]
        for route in product(range(2),repeat=2):
            wrong=F(sum(targets[i]!=route for i in states),len(states))
            if objective!='certified' or wrong==0:
                options.append((sale*(1-wrong)-spoil*wrong,wrong,F(0),F(0)))
        reads=[]
        for k in left:
            totals=[-price,F(0),F(0),F(1)]
            for bit in (0,1):
                g=tuple(i for i in states if rows[i][k]==bit)
                if not g:continue
                child=solve(g,tuple(j for j in left if j!=k))
                for j,x in enumerate(child):totals[j]+=F(len(g),len(states))*x
            reads.append(tuple(totals))
        options=reads if force and reads else options+reads
        return max(options,key=lambda r:(value(r),-r[1],-r[2],-r[3]))
    total=[F(0)]*4
    for keys in product((0,1),repeat=3):
        s=tuple(i for i in states if tuple(rows[i][k] for k in primary)==keys)
        if s:
            for j,x in enumerate(solve(s,remaining if allowed else ())):
                total[j]+=F(len(s),len(states))*x
    return tuple(total)

def compare(obj):
    on=policy(True,obj);off=policy(False,obj)
    def val(r):return r[0]-(human_loss*r[1] if obj=='human' else 0)
    spot,held=F(1,4),F(7,8)
    delta=(held-spot)*(val(on)-val(off))
    wage=min(F(1),delta/2)
    availability=spot+(held-spot)*wage
    expected=[availability*x+(1-availability)*y for x,y in zip(on,off)]
    expected[0]-=wage*wage  # probability of acquisition times flat payment
    def fmt(r):return [str(x) for x in r]
    return dict(available=fmt(on),unavailable=fmt(off),forced_early_reads=fmt(policy(True,obj,True)),
                spot_only=fmt([spot*x+(1-spot)*y for x,y in zip(on,off)]),
                delta=str(delta),wage=str(wage),access=str(availability),optimized=fmt(expected))

if __name__=='__main__':
    result={obj:compare(obj) for obj in ('cash','human','certified')}
    for obj,row in result.items():
        assert F(row['available'][1])==0
        assert F(row['available'][0])==F(51,14)
        assert F(row['forced_early_reads'][0])==3
    assert F(result['cash']['unavailable'][1])==F(2,7)
    (root/'standby.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result,indent=2))
