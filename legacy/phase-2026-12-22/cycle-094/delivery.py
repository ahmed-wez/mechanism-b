"""Run local producer jobs and settle pre-registered scientific data deliveries."""
import json
import sqlite3
import subprocess
import sys
from itertools import combinations

def producer(raw, mode):
    # Three fixture readings, orientations +,+,-, with arbitrary linear fixture drift.
    if mode == 'missing':
        return
    answer = (2*raw[1]-raw[0]-raw[2])//2
    print(json.dumps({'estimate':answer + int(mode == 'stale')}))

def experiment():
    modes = ('deliver', 'missing', 'stale')
    totals = {m:0 for m in modes}
    for spared in range(4):
        clients = sorted(set(range(4))-{spared})
        for mode in modes:
            with sqlite3.connect(':memory:') as db:
                db.execute('create table due (id integer primary key, d0 integer, d1 integer, d2 integer)')
                db.execute('create table inbox (id integer primary key, payload text)')
                for i in clients:
                    delta, drift, bias = 1+i%2, i-2, 4*i
                    raw = [bias+delta, bias+drift+delta,bias+2*drift-delta]
                    db.execute('insert into due values (?,?,?,?)',(i,*raw))
                    result = subprocess.run([sys.executable,__file__,'job',json.dumps(raw),mode],
                                            capture_output=True,text=True,check=True)
                    if result.stdout.strip():
                        db.execute('insert into inbox values (?,?)',(i,result.stdout))
                # The settlement rule sees only outstanding obligations and lodged artifacts.
                refunds = []
                for i,a,b,c,payload in db.execute('select due.*,payload from due left join inbox using(id)'):
                    if payload is None or 2*json.loads(payload)['estimate'] != 2*b-a-c:
                        refunds.append(i)
                assert refunds == ([] if mode=='deliver' else clients)
                totals[mode]+=len(refunds)
    return dict(child_processes=36,all_zero_exit=True,refund_triggers=totals)
if __name__=='__main__':
    if len(sys.argv)>1:
        producer(json.loads(sys.argv[2]),sys.argv[3])
    else:
        print(json.dumps(experiment(),indent=2))
