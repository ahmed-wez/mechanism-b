"""Execute every supported branch of the inherited pricing policy using durable local settlement."""
from fractions import Fraction as F
from pathlib import Path
from itertools import product
import multiprocessing as mp
import sqlite3,tempfile,time,json,statistics

def install(path):
    db=sqlite3.connect(path)
    db.executescript("""
      create table slot(id integer primary key, price text, kind integer, stage text,
          balance text, receipt text, filled integer);
    """)
    db.close()
def command(db,op,key,arg=None):
    with db:
        db.execute('begin immediate')
        if op=='book':
            db.execute("insert into slot values(?,NULL,NULL,'reserved','6','0',0)",(key,))
        elif op=='bind':
            kind,price=arg
            # Deposit of 6 from initial buyer cash 12. On a port it is refunded at offer.
            db.execute("""update slot set price=?,kind=?,stage='offered',balance=?
                          where id=? and stage='reserved'""",(str(price),kind,'12' if kind>=2 else '6',key))
        elif op=='answer':
            row=db.execute('select price,kind,stage from slot where id=?',(key,)).fetchone()
            if row and row[2]=='offered':
                p=F(row[0]);kind=row[1];yes=arg
                charge=p if yes else (0 if kind>=2 else 6)
                filled=int(yes and kind!=0)
                db.execute("update slot set stage='settled',balance=?,receipt=?,filled=? where id=?",
                           (str(12-charge),str(charge),filled,key))
        elif op=='read':
            return db.execute('select balance,receipt,filled from slot where id=?',(key,)).fetchone()
def worker(pipe,path):
    cx=sqlite3.connect(path)
    pipe.send(True)
    while True:
        req=pipe.recv()
        if req is None:break
        pipe.send(command(cx,*req))
    cx.close();pipe.close()
class External:
    def __init__(self,path):
        ctx=mp.get_context('spawn')
        self.pipe,other=ctx.Pipe()
        self.proc=ctx.Process(target=worker,args=(other,path))
        self.proc.start();other.close();assert self.pipe.recv()
    def call(self,*args):
        self.pipe.send(args);return self.pipe.recv()
    def close(self):
        self.pipe.send(None);self.proc.join();self.pipe.close();assert self.proc.exitcode==0
def run(root,order=('internal','external','hybrid','retained copy')):
    policy=json.loads((Path(__file__).parents[1]/'cycle-074/port.json').read_text())[1]
    assert policy['weight']==0 and policy['quotes']==[2,6]
    result=policy['result'];p=list(map(F,result['probabilities']));mass=list(map(F,result['payment_mass']))
    results={}
    for mode in order:
        path=root/(mode+'.db');install(path);cx=sqlite3.connect(path)
        start=time.perf_counter_ns()
        remote=External(path) if mode!='internal' else None
        startup=time.perf_counter_ns()-start
        local=lambda *args:command(cx,*args)
        issuer=remote.call if mode in ('external','retained copy') else local
        respond=remote.call if mode in ('external','hybrid') else local
        durations=[];profit=welfare=F(0);count=key=0
        for s,i,j,a in product(range(2),range(2),range(4),range(4)):
            index=8*s+4*i+j;prob=p[16*a+index]
            if not prob:continue
            value=(2,6)[i];cost=(0,1,3,5)[j]
            price=mass[16*a+index]/prob if a<2 else (2,6)[a-2]
            yes=a<2 or value>=price
            w=prob*((F(7,16),F(9,16))[s] if i else (F(9,16),F(7,16))[s])/8
            for answer in (yes,not yes):
                key+=1;stamp=time.perf_counter_ns()
                local('book',key)
                issuer('bind',key,(a,price))
                # A second ordinary quote for the same reservation arrives before response.
                local('bind',key,(3,99))
                respond('answer',key,answer)
                local('answer',key,not answer) # retry with a conflicting stale response
                balance,receipt,filled=local('read',key)
                durations.append(time.perf_counter_ns()-stamp)
                charge=price if answer else 0 if a>=2 else 6
                assert F(receipt)==charge and F(balance)==12-charge and filled==(answer and a!=0)
                assert F(balance)>=0
                if answer==yes:
                    count+=1;profit+=w*(charge-cost*filled);welfare+=w*(value-cost)*filled
        if remote:remote.close()
        cx.close()
        assert profit==F(result['cash']) and welfare==F(result['surplus'])
        results[mode]=dict(positive_branches=count,settlements=key,cash=str(profit),surplus=str(welfare),
                           worker_start_ns=startup if remote else None,median_ns=int(statistics.median(durations)),
                           total_ns=sum(durations))
    return results
if __name__=='__main__':
    with tempfile.TemporaryDirectory() as t:print(json.dumps(run(Path(t)),indent=2))
