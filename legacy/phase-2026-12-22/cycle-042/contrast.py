"""Learn a matched sham/trace experiment when raw return counts have background load."""
from itertools import product,combinations
from pathlib import Path
import json,runpy

root=Path(__file__).resolve().parent
bench=runpy.run_path(str(root/'discover.py'))
tree=runpy.run_path(str(root/'directory.py'))
mode=json.loads((root/'discover.json').read_text())['procedure']
operations=('idle','sham','trace')

def observe(seq,nuisance,engagement,trace_bias=0):
    initial,slope,drive,lag=nuisance
    prev=0;series=[]
    for t,op in enumerate(seq):
        active=int(op!='idle')
        series.append(initial+slope*t+drive*active+lag*prev+
                      (engagement+trace_bias)*int(op=='trace'))
        prev=active
    return series

def fit():
    standards=[(9,0,0,0),(10,0,0,0),(9,1,0,0),(9,0,1,0),(9,0,0,1)]
    tried=0;strokes=0;resets=0;scored=0
    for length in range(1,6):
        for seq in product(operations,repeat=length):
            if 'trace' not in seq:continue
            # Simulated public fixture exposes known engagement on each trial.
            rows=[(observe(seq,nu,g),g) for nu,g in product(standards,(0,1))]
            tried+=1;strokes+=length*len(rows);resets+=len(rows)
            for weights in product(range(-2,3),repeat=length):
                scored+=1
                if all(sum(a*b for a,b in zip(weights,row))==g for row,g in rows):
                    return dict(sequence=seq,weights=weights,schedules=tried,scored=scored,
                                strokes=strokes,resets=resets)
    raise AssertionError("no calibrated procedure")

def run():
    method=json.loads(json.dumps(fit()))
    def score(nu,flag,bias=0):
        y=observe(method['sequence'],nu,flag,bias)
        return sum(a*b for a,b in zip(y,method['weights']))
    trials=0
    for targets in combinations(range(16),2):
        def query(lo,hi):
            # Series is measured by one pooled binary trip and an integer return counter.
            active=any(bench['trial'](mode,1+(i%2),i,range(lo,hi))[0] for i in targets)
            # Unseen coefficients vary between pools, stay fixed within one series.
            coeff=(21+lo,hi%3-1,lo%5-2,hi%4)
            return score(coeff,int(active))==1
        assert tree['identify'](16,query)==targets
        trials+=1
    assert score((25,2,-1,2),0,1)==score((25,2,-1,2),1)
    return dict(method=method,fresh_two_recipient_jobs=trials,
                trace_only_bias_indistinguishable=True)
if __name__=='__main__':
    out=run()
    (root/'contrast.json').write_text(json.dumps(out,indent=2)+'\n')
    print(out)
