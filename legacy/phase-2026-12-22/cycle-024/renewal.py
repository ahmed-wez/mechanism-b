"""Validate transmitted experimental actions after construction, before deployment."""
from itertools import product
from pathlib import Path
import importlib.util
import json
from batch import training, closed, upper, n, learned
ROOT=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location('acquisition',ROOT.parent/'cycle-021/acquisition.py')
apparatus=importlib.util.module_from_spec(spec)
spec.loader.exec_module(apparatus)
def qualify(g,image,broken,receipt_fault=False):
    seq=json.loads(json.dumps(image))
    if broken:seq[-1]='handoff'
    bench=apparatus.Bench(g)
    paid=0
    def test(candidate):
        nonlocal paid
        paid+=2+len(candidate)
        (operator,bearer),_=bench.run(candidate)
        read_operator='source' if receipt_fault else operator
        return read_operator=='source' and bearer=='relief'
    if not test(seq):
        ops=['handoff','load','couple','prop']+['clamp']*(g>=2)+['spacer']*(g>=3)
        found=None
        for i in reversed(range(len(seq))):
            for op in ops:
                if op!=seq[i]:
                    candidate=seq[:i]+[op]+seq[i+1:]
                    if test(candidate):found=candidate;break
            if found:break
        assert found is not None
        seq=found
    return dict(paid=paid,program=seq,genuine=bench.run(seq)[0]==('source','relief'))
if __name__=='__main__':
    rows={}
    for faults in product((False,True),repeat=3):
        runs=[qualify(i+1,row['method'],f) for i,(row,f) in enumerate(zip(training,faults))]
        assert all(run['genuine'] for run in runs)
        charge=sum(run['paid'] for run in runs)
        rows[str(faults)]=dict(qualification=charge,lead=str(closed(n,learned+charge)-upper(n)))
    falsified=qualify(3,training[2]['method'],True,True)
    assert not falsified['genuine']
    (ROOT/'renewal.json').write_text(json.dumps(dict(repairs=rows,shared_fault=falsified),indent=2))
    print(rows,falsified)
