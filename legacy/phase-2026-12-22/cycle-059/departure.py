"""Day-two exit after a cohort privately learns its own demand."""
from fractions import Fraction as F
import json

R=F(13,4)
p=(F(1,4),F(1,2),F(1,4))
outside=F(9,4)
def check(cap):
    states=[]
    profit=miss=member=0
    for d1,a in enumerate(p):
        B=R+outside-F(3,2)-int(d1>0)
        for d2,b in enumerate(p):
            # Late information allows exact stocking on day two. The
            # approved first-day work and full-service route are fixed.
            opts=[]
            for work,material,income in [('spot',0,outside),('invoice',F(1,2),F(13,4)),('idle',0,0)]:
                for served in range(d2+1):
                    spend=material+served+F(served>0,2)
                    e=B-spend+income-R
                    if B<spend or e<0:continue
                    fee=e/2 if cap is None else min(e/2,cap)
                    opts.append((e-fee+4*served,served,fee,work))
            best=max(opts)
            # On exit the account still holds B and the worker earns spot
            # elsewhere. Count the change in principal as financier P&L.
            opts.append((outside,0,B-R,'exit'))
            choice=max(opts)
            assert sum(z[0]==choice[0] and z[3]=='exit' for z in opts)==(choice[3]=='exit')
            profit+=a*b*choice[2]
            member+=a*b*(4*d1+choice[0])
            miss+=a*b*(d2-choice[1])
            states.append(dict(first=d1,next=d2,choice=choice[3],equity_change=str(choice[2])))
    return dict(states=states,member=str(member),profit=str(profit),misses=str(miss),
                principal_loss_cases=str(sum(p[z['first']]*p[z['next']] for z in states
                                             if F(z['equity_change'])<0)))
if __name__=='__main__':
    rows={'half':check(None),'capped':check(F(1,5))}
    assert rows['half']['principal_loss_cases']=='3/16'
    assert rows['capped']['principal_loss_cases']=='0'
    print(json.dumps(rows,indent=2))
