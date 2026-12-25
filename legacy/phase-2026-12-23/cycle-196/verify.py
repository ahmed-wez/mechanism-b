"""Check reported successes independently against individual evaluator records."""
import json,sys,tarfile
from collections import defaultdict,Counter
from pathlib import Path
def main(path):
    runs=json.loads(Path('ledger.json').read_text());data=defaultdict(dict)
    with tarfile.open(path,'r|gz') as f:
        for item in f:
            n=Path(item.name).parts
            if not (item.isfile() and 'predictions' in n and n[-1].endswith('.json') and '__' in n[-1]):continue
            d=json.load(f.extractfile(item));key=(n[1],n[2]);task=n[-1][:-5]
            assert task not in data[key]
            data[key][task]=d.get('eval_result')
    replay=json.loads(Path('replay.json').read_text());out={}
    Path('outcomes.json').write_text(json.dumps({name:{i:rec for (r,i),rec in data.items() if r==name} for name in runs},separators=(',',':'))+'\n')
    for name,run in runs.items():
        keys=Counter();bad=[]
        for i,a in run['agents'].items():
            if a['submitted'] is None:continue
            raw=data[name,i]; got={t for t,v in raw.items() if v=='resolved'}
            scope=set(raw) if i=='initial' else set(replay[name]['tasks'])
            if got&scope!=set(a['solved']):bad.append(i)
            keys.update(raw.values())
        out[name]=dict(outcome_counts=dict(keys),mismatches=bad)
    print(out)
    assert all(not v['mismatches'] for v in out.values())
    Path('checks.json').write_text(json.dumps(out,indent=2)+'\n')
if __name__=='__main__':main(sys.argv[1])
