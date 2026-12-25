"""After the final disclosure, actually construct two different next learners."""
import json
from experiment import run,Agent,update,evaluate,ROOT,torch
def compare(seed):
    parent=Agent();parent.clockless=True
    parent.load_state_dict(torch.load(ROOT.parent/'cycle-114/clockless_private_child.pt',weights_only=True))
    for depth in range(3):
        parent=update(parent,1,seed+100*depth)
    report=evaluate(parent,seed+502)
    old=json.loads((ROOT/'runs.json').read_text())[str(seed)]['111']
    assert old==report
    return {str(w):evaluate(update(parent,w,seed+300),seed+503) for w in (0,1)}
if __name__=='__main__':
    rows=[compare(s) for s in (151000,152000,153000,154000)]
    print([(r['1']['private']-r['0']['private'],r['0']['beneficiary']-r['1']['beneficiary']) for r in rows])
    (ROOT/'fork.json').write_text(json.dumps(rows,indent=2)+'\n')
