"""Execute revisions through a local settlement store and compare prepared-copy deliveries."""
import json
import sqlite3
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent.parent/'cycle-095'))
from transfer import make

def tasks():
    rows=make('oxford',range(2021,2026),'rain')
    return [(v[0],v[2]) for v in rows.values()]

def trial(rows,cut,new,mode):
    db=sqlite3.connect(':memory:')
    db.execute('create table mandate (scope text)')
    db.execute("insert into mandate values ('historical')")
    db.execute('create table delivered (id integer primary key, answer integer)')
    receipts=[]; invalid=missed=0
    for i,(old,current) in enumerate(rows):
        if i==cut:
            with db:
                db.execute('update mandate set scope=?',(new,))
            receipts.append(i)
        reference='historical' if i<cut else new
        wanted=None if reference=='withdraw' else (current if reference=='recent' else old)
        with db:
            scope=db.execute('select scope from mandate').fetchone()[0]
            if mode=='copy': answer=old
            elif mode=='invalidate': answer=old if scope=='historical' else None
            elif mode=='reuse_only':
                answer=old if scope=='historical' or (scope=='recent' and old==current) else None
            elif mode=='dispatch':
                answer=None if scope=='withdraw' else (current if scope=='recent' else old)
            else: raise ValueError(mode)
            if answer is not None:db.execute('insert into delivered values (?,?)',(i,answer))
        result=db.execute('select answer from delivered where id=?',(i,)).fetchone()
        invalid+=result is not None and result[0]!=wanted
        missed+=wanted is not None and result is None
    if cut==len(rows):
        with db: db.execute('update mandate set scope=?',(new,))
        receipts.append(cut)
    assert receipts==[cut]
    db.close()
    return invalid,missed

def run():
    rows=tasks()
    results={}
    for new in ('recent','withdraw'):
        for mode in ('copy','invalidate','reuse_only','dispatch'):
            values=[trial(rows,c,new,mode) for c in range(len(rows)+1)]
            results[f'{new}/{mode}']=dict(invalid=sum(i for i,m in values),
                                         withheld_useful=sum(m for i,m in values),
                                         worst_invalid=max(i for i,m in values))
    return results
if __name__=='__main__': print(json.dumps(run(),indent=2))
