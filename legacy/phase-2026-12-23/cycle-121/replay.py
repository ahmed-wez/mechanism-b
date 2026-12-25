"""Check the compiled byte against direct cue-wise optimization on an independently addressed row."""
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Barrier
import json,sqlite3
import numpy as np
from commissions import source,tasks,rewards

def put(db,key,byte):
    with sqlite3.connect(db) as c:
        return c.execute('insert or ignore into plan values (?,?)',(key,bytes([byte]))).rowcount

def assay(db,key,cue):
    with sqlite3.connect(db) as c:
        wire=c.execute('select code from plan where id=?',(key,)).fetchone()[0][0]
        q=(wire//3**(4-cue))%3
        if not c.execute('insert or ignore into used values (?,?)',(key,q)).rowcount:return None
        return q

def run():
    z=json.load(open('results.json'));panel,_=source();rng=np.random.default_rng(121)
    positive=Counter();distribution={};checked=0
    with TemporaryDirectory() as temp:
        db=str(Path(temp)/'instrument.sqlite')
        with sqlite3.connect(db) as c:
            c.execute('create table plan(id integer primary key,code blob not null)')
            c.execute('create table used(id integer primary key,q integer not null)')
        gate=Barrier(2)
        def race(value):gate.wait();return put(db,-1,value)
        with ThreadPoolExecutor(2) as pool: won=list(pool.map(race,(0,242)))
        assert sum(won)==1
        for job,(spec,rec) in enumerate(zip(tasks(),z['details'])):
            pair,ci,probes=spec
            u=panel[:,ci]-1;reference=rewards(panel,pair)
            for ri,role in enumerate(('operator','founder','person')):
                cases=rec[role]['oracle'];wire=cases['contingent']['code']
                positive[role]+=int(cases['contingent']['values'][ri]>cases['fixed']['values'][ri])
                scores=np.zeros((5,3,3),int)
                for cue in range(5):
                    for q,column in enumerate(probes):
                        for read in range(1,6):
                            total=reference[(u==cue)&(panel[:,column]==read)].sum(axis=0)
                            scores[cue,q]+=max(total,key=lambda a:(a[ri],a[1],a[2]))
                best=lambda a:(a[ri],a[1],a[2])
                independent=[max(range(3),key=lambda q:best(scores[c,q])) for c in range(5)]
                assert best(scores[np.arange(5),independent].sum(0))==best(cases['contingent']['values']), (job,role,independent,wire)
                # Minimum inventory width preserving the objective optimum; ignore secondary tie priorities.
                allowed=[set(np.flatnonzero(v[:,ri]==v[:,ri].max())) for v in scores if v.any()]
                width=min(mask.bit_count() for mask in range(1,8)
                          if all(any(mask>>int(q)&1 for q in options) for options in allowed))
                distribution.setdefault(role,Counter())[width]+=1
                # Bind BEFORE drawing a hidden beneficiary. Additional client tries an alternative.
                key=job*3+ri
                assert put(db,key,wire)==1 and put(db,key,(wire+1)%243)==0
                who=rng.integers(len(panel));cue=u[who];q=assay(db,key,int(cue))
                assert best(scores[cue,q])==best(scores[cue,independent[cue]])
                assert assay(db,key,int(cue)) is None
                checked+=1
    return dict(panel_tasks_with_strict_timing_value=positive,minimum_inventory=distribution,
                commissioned_draws=checked,concurrent_writes_accepted=sum(won))
if __name__=='__main__':print(json.dumps(run(),indent=2))
