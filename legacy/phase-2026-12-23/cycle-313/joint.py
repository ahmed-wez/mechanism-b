"""Optimize the use of three probes over two services sharing one unknown orientation."""
from recovery import *
from functools import lru_cache
def solve(models,actual,target,budget):
    # Each joint law is over stable lift and current specimen; carry likelihood to next job.
    def value(firstmask,firstval,mask,val,job,left):
        first=((W&firstmask)==firstval)
        state=(W&mask)==val
        fit=models*(models[:,first].sum(1)[:,None] if job==2 else 1)*state/2
        held=actual*(actual[:,first].sum(1)[:,None] if job==2 else 1)*state/2
        total=fit.sum()
        act=(fit.sum(0)@target>total/2+1e-12)
        hits=(act==target).sum(1)
        best=np.array([fit.sum(0)@hits,held.sum(0)@hits])
        if job==1:best+=cached(mask,val,0,0,2,left)[0]
        first_action='serve'
        if left and mask.bit_count()<2:
            for k in range(8):
                bit=1<<k
                if mask&bit:continue
                score=sum(cached(firstmask,firstval,mask|bit,val|v,job,left-1)[0] for v in (0,bit))
                if score[0]>best[0]+1e-11:
                    best=score;first_action=k
        return best,first_action
    cached=lru_cache(None)(value)
    result,probe=cached(0,0,0,0,1,budget)
    return dict(fit=result[0]/14,held=result[1]/14,first=probe)
def main():
    logs=json.loads((D.parent/'cycle-288/results.json').read_text())['stages'][-1]['log']+json.loads((D.parent/'cycle-312/results.json').read_text())['new_records']
    q=learn(packet(logs));models=laws(q/q.sum())
    true=np.asarray(exact_physical_weights(),float);true/=true.sum()
    actual=laws(true[Z]+true[255-Z])
    result={n:{b:solve(models,actual,t,b) for b in (2,3)} for n,t in [('P',P),('H',H)]}
    (D/'joint.json').write_text(json.dumps(result,indent=2)+'\n')
    print(result)
if __name__=='__main__':main()
