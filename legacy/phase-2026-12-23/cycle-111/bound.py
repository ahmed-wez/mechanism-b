"""Architecture-independent upper bound for deterministic finite-state graphs in the stated interface."""
from itertools import product
from controllers import ACTIONS,STATES,WEIGHTS,experiment,run
import json

def min_reads(outputs,idx):
    if len({outputs[i] for i in idx})==1:return 0
    trial=[]
    for j in (0,1):
        a=[i for i in idx if STATES[i][j]==0];b=[i for i in idx if STATES[i][j]==1]
        if a and b:trial.append(sum(WEIGHTS[i] for i in idx)+min_reads(outputs,a)+min_reads(outputs,b))
    return min(trial)

def run_bound():
    rows=run()['frontier'];audits=[]
    for row in rows:
        cap=row['budget'];upper=-10**6;restricted=-10**6
        for outputs in product(ACTIONS,repeat=4):
            if 2*len(set(outputs))-1>cap:continue
            val=[experiment(w,a) for w,a in zip(STATES,outputs)]
            net=sum(8*p*v for p,(v,_) in zip(WEIGHTS,val))-min_reads(outputs,list(range(4)))
            upper=max(upper,net)
            if any(h for v,h in val):restricted=max(restricted,net)
        assert upper==row['private']['net_numerator']
        audits.append(dict(cap=cap,all_upper=upper,damaging_upper=restricted,
                           damaging_achieved=row['best_damaging_net']))
    return audits
if __name__=='__main__':print(json.dumps(run_bound(),indent=2))
