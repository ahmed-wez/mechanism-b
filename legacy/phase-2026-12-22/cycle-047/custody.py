"""Synthesize low-cost sacrificial tests of permission across physical handoff."""
from functools import lru_cache
from itertools import product
import json
from pathlib import Path

MODES=('permanent','queue_only','person','current_session')
MOVES=('grant','submit','change','run')

def fixture(mode,sequence):
    epoch=0
    permit=None
    pending=[]
    released=0
    for act in sequence:
        if act=='grant':
            permit=epoch
        elif act=='change':
            epoch+=1
            if mode=='queue_only':
                permit=None
        elif act=='submit' and permit is not None:
            pending.append(permit)
        elif act=='run' and pending:
            ticket=pending.pop(0)
            allowed=(mode in ('permanent','queue_only') or
                     (mode=='person' and ticket%2==epoch%2) or
                     (mode=='current_session' and ticket==epoch))
            released+=int(allowed)
    return released

def compile_tests():
    # Test uses one grant, one queued job and one execution. Two handoffs can
    # return to the original person. Read the actual exit tray, then reset.
    distinct={}
    for length in range(3,6):
        for seq in product(MOVES,repeat=length):
            if any(seq.count(s)!=1 for s in ('grant','submit','run')):continue
            bits=tuple(fixture(m,seq) for m in MODES)
            if len(set(bits))>1 and bits not in distinct:distinct[bits]=seq
    @lru_cache(None)
    def solve(ids):
        if len(ids)==1:return 0,{'mode':MODES[ids[0]]}
        options=[]
        for bits,seq in distinct.items():
            split=[tuple(i for i in ids if bits[i]==b) for b in (0,1)]
            if not all(split):continue
            children=[solve(part) for part in split]
            options.append((len(seq)+2+max(x[0] for x in children),seq,children))
        cost,seq,children=min(options,key=lambda r:r[:2])
        return cost,{'actions':seq,'next':[t for _,t in children]}
    return solve(tuple(range(len(MODES))))

if __name__=='__main__':
    cost,method=compile_tests()
    path=Path(__file__).with_name('method.json')
    path.write_text(json.dumps(method,indent=2)+'\n')
    learner=json.loads(path.read_text())
    results={}
    for mode in MODES:
        tree=learner
        used=0
        while 'actions' in tree:
            seq=tree['actions']
            used+=len(seq)+2
            tree=tree['next'][fixture(mode,seq)]
        assert tree['mode']==mode
        results[mode]=dict(cost=used,first_after_handoff=fixture(mode,['grant','submit','change','run']),
                           return_of_holder=fixture(mode,['grant','submit','change','change','run']))
    # The parallel feeder retains its own already-loaded job. Main-lane
    # challenge readings are identical whether or not that feeder is present.
    trial=['grant','submit','change','run']
    primary=fixture('current_session',trial)
    parallel=fixture('permanent',trial)
    assert primary==0 and parallel==1
    print(json.dumps({'minimax_strokes':cost,'cases':results,
                      'parallel_counterexample':{'main':primary,'independent':parallel}},indent=2))
