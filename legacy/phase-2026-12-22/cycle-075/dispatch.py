"""Local one-slot print queue with three supported quote lifetimes."""
import sqlite3

class Queue:
    def __init__(self,path,lifetime):
        self.db=sqlite3.connect(path,isolation_level=None)
        self.db.execute('pragma synchronous=FULL')
        self.db.executescript('''
            create table if not exists job(id integer primary key,stage text,quote text,locked text);
            create table if not exists output(id integer primary key,body text);
        ''')
        self.lifetime=lifetime

    def call(self,key,action,body=''):
        db=self.db
        db.execute('begin immediate')
        try:
            row=db.execute('select stage,quote,locked from job where id=?',(key,)).fetchone()
            result=None
            if action=='offer' and row is None:
                db.execute('insert into job values(?,?,?,?)',(key,'quoted',body,body))
            elif action=='edit' and row and row[0]!='printed':
                db.execute('update job set quote=? where id=?',(body,key))
            elif action=='view' and row:
                result=row[2] if self.lifetime=='offer' or row[0]!='quoted' and self.lifetime=='accept' else row[1]
            elif action=='accept' and row and row[0]=='quoted':
                locked=row[2] if self.lifetime=='offer' else row[1]
                db.execute('update job set stage=?,locked=? where id=?',('accepted',locked,key))
            elif action=='print' and row and row[0]=='accepted':
                final=row[1] if self.lifetime=='print' else row[2]
                db.execute('insert into output values(?,?)',(key,final))
                db.execute("update job set stage='printed' where id=?",(key,))
            elif action=='receipt':
                r=db.execute('select body from output where id=?',(key,)).fetchone()
                result=r[0] if r else None
            db.execute('commit')
            return result
        except BaseException:
            db.execute('rollback')
            raise

    def close(self):
        self.db.close()
