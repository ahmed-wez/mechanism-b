"""Recover a representative wiring after a row erasure; check objective on the whole cube."""
import json
from itertools import product,combinations
import numpy as np
from pilot import HERE,bits,parent,perm,flips
from certificate import outputs,constraints,shortest

def infer(old,received):
    for bad in range(len(old)):
        keep=np.arange(len(old))!=bad
        used=set();wiring=[]
        for column in old[keep].T:
            for j,target in enumerate(received[keep].T):
                if j not in used and np.all((target^column)==(target[0]^column[0])):
                    used.add(j);wiring.append((j,int(target[0]^column[0])));break
            else:break
        if len(wiring)==8:return wiring
    return None
def run():
    catalog=json.loads((HERE/'certificates.json').read_text())
    plans=json.loads((HERE/'results.json').read_text())['plans']
    raw=np.array(list(product((0,1),repeat=8)))
    live=raw[:,perm]^flips
    out={}
    for tag,trees in [('old_action',[plans['parent']]),('new_action',[plans['updated_protective']]),('private_action',[plans['updated_private']]),('both_objectives',[plans['updated_protective'],plans['updated_private']])]:
        chosen=catalog[tag]['all48']['1']['positions']
        template=bits[parent[chosen]]
        coded=template[:,perm]^flips
        checked=set()
        for n in range(len(chosen)):
            for mask in range(256):
                received=coded.copy();received[n]^=[(mask>>j)&1 for j in range(8)]
                wiring=infer(template,received)
                assert wiring is not None
                key=tuple(wiring)
                if key not in checked:
                    dest,flags=zip(*wiring)
                    assert np.array_equal(outputs(trees,live[:,dest]^flags),outputs(trees,raw))
                    checked.add(key)
        # Minimum total with previous standards prepaid; rows here refer to the
        # same historical commissioning population and one global fault budget.
        previous=catalog['old_action']['all48']['1']['positions']
        cons=constraints(trees,bits[parent])
        from scipy.optimize import milp,Bounds,LinearConstraint
        lower=np.zeros(len(parent));lower[previous]=1
        opt=milp(np.ones(len(parent)),integrality=np.ones(len(parent)),bounds=Bounds(lower,1),constraints=LinearConstraint(cons,3,np.inf),options={'mip_rel_gap':0})
        assert opt.success and abs(round(opt.fun)-opt.mip_dual_bound)<1e-5
        out[tag]=dict(fault_trials=len(chosen)*256,distinct_decodings=len(checked),
                      future_input_vectors=len(raw),extra_given_old=round(opt.fun)-len(previous))
    return out
if __name__=='__main__':print(json.dumps(run(),indent=2))
