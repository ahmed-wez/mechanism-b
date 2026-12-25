"""Conditional obedience, optimal commitment and the two parties' actual refusal payoffs."""
from fractions import Fraction as F
from collections import defaultdict
from pathlib import Path
import sys,json
sys.path.insert(0,str(Path(__file__).resolve().parent.parent/'cycle-109'))
from routing import data

def group(row,view):
    _,m,t,_,_=row
    if view=='season':return ((m%12)//3,)
    if view=='temperature':return (t//2,)
    return ((m%12)//3,t//2)

def quantize(f):return 0 if f==0 else (1 if f<3 else 2)

def profits(p):
    return sum(x*y for x,y in zip(p,(1,1,3)))

def routing(p,c):
    z,m,s=p
    options={'general':F(1),'winter':3*s}
    if c is not None:options['inspect']=profits(p)-c
    return max(options,key=options.get)

def train(rows,view):
    bins=defaultdict(lambda:[0,0,0])
    for row in rows:bins[group(row,view)][quantize(row[3])]+=1
    return {g:tuple(F(x,sum(xs)) for x in xs) for g,xs in bins.items()}

def plan(p,mode,c):
    z,m,s=p
    if mode=='refuse':return routing(p,c),F(0)
    if mode=='sale':return 'inspect',F(0) # purchased feed already in hand
    if mode=='veto':return 'pool',F(1)
    if mode=='commit':
        bound=2*s
        if c is not None and c<1:bound=min(bound,c*s/(1-c))
        return 'pool', min(1,bound/m) if m else F(1)
    # Truthful binary communication; best response to the frost message.
    if m+s==0:return 'general',F(1)
    return routing((0,m/(m+s),s/(m+s)),c),F(1)

def evaluate(rows,table,view,c,mode):
    cash=harm=benefit=inspections=F(0)
    for row in rows:
        g=group(row,view)
        if g not in table:g=min(table,key=lambda k:sum(abs(i-j) for i,j in zip(k,g)))
        p=table[g];t=quantize(row[3]);action,x=plan(p,mode,c)
        if mode=='binary' and t==0:action='general'
        if action=='pool':
            winter=(0,x,1)[t]
        elif action=='inspect':
            winter=int(t==2)
            if mode!='sale':cash-=c;inspections+=1
        elif action=='winter':winter=1
        else:winter=0
        cash+=winter*3*int(t==2)+1-winter
        harm+=(1-winter)*int(t!=0)
        benefit+=(1-winter)*int(t==0)/F(16)
    return dict(cash=cash,exposures=harm,recipient=benefit-4*harm,paid_reads=inspections)

def run():
    rows=data();old=[r for r in rows if r[0]<=2000];val=[r for r in rows if 2001<=r[0]<=2015]
    test=[r for r in rows if r[0]>=2016];views=('season','temperature','joint')
    out=[]
    for c in (None,F(1,8),F(0)):
        scores={v:evaluate(val,train(old,v),v,c,'refuse')['cash'] for v in views}
        v=max(scores,key=scores.get);table=train(old+val,v)
        for segment,rs in [('calibration',old+val),('later',test)]:
            stats={m:evaluate(rs,table,v,c,m) for m in ('refuse','sale','binary','commit','veto')}
            for mode in ('sale','veto'):
                # Minimum nonnegative payment for recipient participation vs refusal.
                stats[mode]['minimum_payment']=max(0,stats['refuse']['recipient']-stats[mode]['recipient'])
                stats[mode]['founder_after_payment']=stats[mode]['cash']-stats[mode]['minimum_payment']
            out.append(dict(price=c,view=v,validation=scores,segment=segment,n=len(rs),outcomes=stats))
    return out
if __name__=='__main__':print(json.dumps(run(),indent=2,default=str))
