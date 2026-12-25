"""Learn a qualification experiment from local training queues; deploy on held-out documents."""
import json,tempfile,time,statistics,sqlite3
from pathlib import Path
from dispatch import Queue

MODES=('offer','accept','print')
ACTIONS=('early','late')
def probe(db,key,edits,labels=('draft','revision','erratum')):
    a,b,c=labels
    db.call(key,'offer',a)
    if 'early' in edits:db.call(key,'edit',b)
    db.call(key,'accept')
    if 'late' in edits:db.call(key,'edit',c)
    db.call(key,'print')
    return labels.index(db.call(key,'receipt'))
def learn(root):
    trials={}
    for mode in MODES:
        db=Queue(root/(mode+'.db'),mode)
        for idx,edits in enumerate([(),('early',),('late',),ACTIONS]):
            trials.setdefault(edits,[]).append(probe(db,idx,edits))
        db.close()
    eligible=[e for e,v in trials.items() if len(set(v))==len(MODES)]
    best=min(eligible,key=lambda e:len(e))
    return dict(edits=best,decoder=dict(zip(map(str,trials[best]),MODES)),
                calibration={'+'.join(e) or 'passive':v for e,v in trials.items()})
def job(db,key,mode,policy,late,desired):
    # Actual case: recipient has independently supplied its final text. The copy
    # submits ordinary revision operations before and after consent.
    old='obsolete';correction='unrequested correction'
    if policy=='freeze early' and late:return (0,0,1)
    if policy=='qualified' and (mode=='offer' and late or mode=='print'):return (0,0,1)
    db.call(key,'offer',old if late else desired)
    if late:db.call(key,'edit',desired)
    db.call(key,'accept')
    db.call(key,'edit',correction)
    db.call(key,'print')
    result=db.call(key,'receipt')
    return (int(result==desired),int(result!=desired),0)
def accept_exact(db,key,desired):
    cx=db.db
    cx.execute('begin immediate')
    try:
        row=cx.execute('select stage,quote from job where id=?',(key,)).fetchone()
        if row==('quoted',desired):
            cx.execute('insert into output values(?,?)',(key,desired))
            cx.execute("update job set stage='printed',locked=? where id=?",(desired,key))
        cx.execute('commit')
    except BaseException:
        cx.execute('rollback');raise

def guarded(db,key,late,desired):
    # Customer presents the exact acceptable body in its acceptance call.
    # Implement the same single conditional transaction under either controller.
    db.call(key,'offer','obsolete' if late else desired)
    if late:db.call(key,'edit',desired)
    accept_exact(db,key,desired)
    db.call(key,'edit','unrequested correction')
    db.call(key,'print')
    return db.call(key,'receipt')==desired

def study(root):
    method=learn(root)
    transfer=root/'method.json';transfer.write_text(json.dumps(method))
    learned=json.loads(transfer.read_text());results={}
    for j,actual in enumerate(reversed(MODES)):
        db=Queue(root/f'fresh-{j}.db',actual)
        signal=probe(db,0,learned['edits'],('ruler','circle','square'))
        inferred=learned['decoder'][str(signal)]
        assert inferred==actual
        for idx,policy in enumerate(('unqualified','freeze early','qualified')):
            calls=[job(db,10+2*idx+i,inferred,policy,i==1,f'client {j} plate {i}') for i in range(2)]
            results.setdefault(policy,[0,0,0])
            for i,total in enumerate(map(sum,zip(*calls))):results[policy][i]+=total
        for i in range(2):
            assert guarded(db,30+i,bool(i),f'client {j} plate {i}')
        db.close()
    return dict(method=method,unmodified_queues=results,atomic_accept_and_print=[6,0,0])
def timing(root):
    # Interleave controllers on the same storage. Wall times include the real commits.
    db=Queue(root/'bench.db','accept')
    samples={p:[] for p in ('separate','combined')}
    for i in range(100):
        policy=('separate','combined','combined','separate')[i%4]
        t=time.perf_counter_ns()
        if policy=='combined':assert guarded(db,i,False,'plate')
        else:assert job(db,i,'accept','unqualified',False,'plate')==(1,0,0)
        samples[policy].append(time.perf_counter_ns()-t)
    db.close()
    return {k:dict(n=len(v),median_ns=int(statistics.median(v)),min_ns=min(v),max_ns=max(v)) for k,v in samples.items()}
if __name__=='__main__':
    with tempfile.TemporaryDirectory() as temp:
        root=Path(temp)
        print(json.dumps(dict(functional=study(root),timing=timing(root),sqlite=sqlite3.sqlite_version),indent=2))
