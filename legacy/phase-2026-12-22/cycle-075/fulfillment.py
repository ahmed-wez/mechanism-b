"""Two durable transaction boundaries and a beneficiary-owned order register."""
from pathlib import Path
import sqlite3,tempfile,json

def endpoint(path):
    cx=sqlite3.connect(path)
    cx.executescript("""
        create table if not exists request(id integer primary key, label text);
        create table if not exists delivered(line integer primary key, source_key text,
                                              request_id integer, label text);
    """)
    return cx
def submit(cx,rule,skey,rid,label):
    with cx:
        cx.execute("begin immediate")
        if rule=='order':
            if cx.execute('select label from request where id=?',(rid,)).fetchone()!=(label,):return
        column={'content':'label','source':'source_key','order':'request_id'}.get(rule)
        if column:
            val={'label':label,'source_key':skey,'request_id':rid}[column]
            if cx.execute('select 1 from delivered where '+column+'=?',(val,)).fetchone():return
        cx.execute('insert into delivered(source_key,request_id,label) values(?,?,?)',(skey,rid,label))
def trial(root,i,rule,case):
    path=root/f'endpoint{i}.db';client=root/f'client{i}.db'
    sink=endpoint(path)
    later=case in ('new same content','reset reuses key')
    with sink:sink.executemany('insert into request values(?,?)',[(1,'tile')]+([(2,'tile')] if later else []))
    cx=sqlite3.connect(client)
    cx.execute('create table journal(state text)')
    with cx:cx.execute("insert into journal values('pending')")
    if case!='before first commit':submit(sink,rule,'one',1,'tile')
    # Sender terminates before recording the acknowledgement in both ambiguous cases.
    cx.close();sink.close()
    cx=sqlite3.connect(client);sink=endpoint(path)
    assert cx.execute('select state from journal').fetchone()==('pending',)
    key='two' if case in ('copy renumbers','new same content') else 'one'
    if rule!='abstain' or later:submit(sink,rule,key,2 if later else 1,'tile')
    with cx:cx.execute("update journal set state='finished'")
    counts=dict(sink.execute('select request_id,count(*) from delivered group by request_id'))
    ids=[1,2] if later else [1]
    out=[sum(counts.get(n,0)==0 for n in ids),sum(max(0,counts.get(n,0)-1) for n in ids)]
    cx.close();sink.close()
    return out
def main(root):
    cases=('before first commit','after first commit','copy renumbers','new same content','reset reuses key')
    rules=('abstain','retry','content','source','order')
    return {r:{c:trial(root,i*len(cases)+j,r,c) for j,c in enumerate(cases)} for i,r in enumerate(rules)}
if __name__=='__main__':
    with tempfile.TemporaryDirectory() as t:print(json.dumps(main(Path(t)),indent=2))
