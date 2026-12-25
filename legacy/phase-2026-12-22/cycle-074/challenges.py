"""Matched architecture, private experiments, competitor, enrollment and visibility tests."""
from finance import F,solve
import json
def run():
    rows=[]
    cases=[
      ('reported menu',dict(visibility='public')),
      ('sealed menu',dict(visibility='hidden')),
      ('conceal and pool',dict(visibility='hidden',pooling=True)),
      ('no seller constraints',dict(visibility='free')),
      ('cheap private clue',dict(visibility='hidden',lab_cost=F(1,256))),
      ('costly private clue',dict(visibility='hidden',lab_cost=F(1,16))),
      ('half-refundable premium cap',dict(visibility='hidden',cap=F(1,2))),
      ('fully refundable enrollment',dict(visibility='hidden',cap=0)),
      ('copy quotes 11/2',dict(visibility='hidden',outside_price=F(11,2))),
      ('seller may also quote 2',dict(visibility='public',reprice=True))]
    for d in (F(3,8),F(7,16)):
        for name,kw in cases:
            for w in (0,F(1,4)):
                r=solve(d,w,**kw)
                assert 'cash' in r
                rows.append(dict(case=name,delta=d,weight=w,**r))
    return rows
if __name__=='__main__':print(json.dumps(run(),indent=2,default=str))
