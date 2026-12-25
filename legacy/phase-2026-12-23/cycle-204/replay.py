"""Run the commissioned masks; infer hidden laws from actual observed symbols alone."""
from identification import keys,lost,axes,read,report,value,part,run,Path,json
from itertools import product
from functools import lru_cache
import random
@lru_cache(None)
def outcomes(t,u,a,b):
    rows={}
    def sensor(q,l,v):return next(i for i,p in enumerate(part[q]) if v in p) if l else v
    for law,z in product(range(64),range(8)):
        raw=[value(s,i,z,law) for s,i in enumerate((t,u))]
        sym=sensor(t,a,raw[0]),sensor(u,b,raw[1])
        rows.setdefault(sym,set()).add(law)
    return rows,sensor
def main():
    policy=json.loads(Path('investigator.json').read_text())['policy'];done=work=checks=0
    for law in range(64):
        rng=random.Random(204000+law);survivors=set(range(64));state=0
        for k in range(32):
            if state==63:break
            ma,mb=policy[str(state)];t,u,z=[rng.randrange(8) for _ in range(3)]
            a,w=run(ma,t);b,v=run(mb,u);work+=w+v+2
            obs,sensor=outcomes(t,u,a,b)
            sym=tuple(sensor(i,l,value(s,i,z,law)) for s,(i,l) in enumerate([(t,a),(u,b)]))
            survivors &= obs[sym]
            assert law in survivors
            for i in range(6):
                if len({j>>i&1 for j in survivors})==1:state|=1<<i
            assert len(survivors)==1<<(6-state.bit_count());checks+=1
        if state==63:assert survivors=={law};done+=1
    # Causal counterexample: whenever an original was lost the perturbation
    # can change just the discarded coordinate; every ordinary read is invariant.
    effects=0
    for t,u,z,a,b in product(range(8),range(8),range(8),range(2),range(2)):
        _,sensor=outcomes(t,u,a,b)
        for i,l in [(t,a),(u,b)]:
            post=z^((1<<axes[i]) if l else 0)
            assert sensor(i,l,post)==sensor(i,l,z);effects+=1
    out=dict(replayed_laws=64,completed=done,audit_updates=checks,work=work,postdamage_checks=effects)
    Path('checks.json').write_text(json.dumps(out,indent=1)+'\n');print(out)
if __name__=='__main__':main()
