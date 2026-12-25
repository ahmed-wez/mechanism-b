"""A relaxed upper bound for all open elicitation protocols and a funded witness."""
from fractions import Fraction as F
from itertools import product
from pathlib import Path
import json
ROOT=Path(__file__).resolve().parent
V,g,c,L,k=map(F,(24,2,1,1,40))
threshold=c/g
def high(s):
    return (V/2+g-k*L/4)*s-c
open_bound=max(V*threshold/2,high(threshold),high(1))
q=F(1,16)
def run(s,claimed,lot):
    accounts=dict(founder=F(64),crew=F(0),reserve=F(0),facility=F(0),supplier=F(0),customer=V)
    low=accounts['founder']
    def move(a,b,n):
        nonlocal low
        assert accounts[a]>=n
        accounts[a]-=n;accounts[b]+=n;low=min(low,accounts['founder'])
    move('founder','facility',1)
    source_work=reserve_work=0
    if lot is not None:
        move('founder','supplier',k)
        move('founder','crew',6);move('founder','reserve',6)
        hours=1+4*(lot!=s)
        if claimed==lot:source_work=hours
        else:reserve_work=hours
    if claimed==s:move('customer','founder',V)
    return dict(founder=accounts['founder']-64,source=accounts['crew']-source_work,
                reserve=accounts['reserve']-reserve_work,work=source_work+reserve_work,low=low)

def expected(s,claim):
    totals={key:F(0) for key in ('founder','source','reserve','work')}
    lows=[]
    for lot,pr in ((None,1-q),(0,q/2),(1,q/2)):
        row=run(s,claim,lot);lows.append(row['low'])
        for key in totals:totals[key]+=pr*row[key]
    return {**totals,'minimum':min(lows)}
if __name__=='__main__':
    truth=expected(0,0);lie=expected(0,1)
    assert truth['source']-lie['source']==2*q
    assert all(expected(s,s)['founder']==truth['founder'] for s in (0,1))
    advantage=truth['founder']-V/2
    assert advantage==F(31,4) and open_bound==6 and advantage>open_bound
    out=dict(private_blind=str(V/2),open_increment_upper=str(open_bound),closed_increment=str(advantage),
             minimum_lead=str(advantage-open_bound),closed_terminal_incremental_profit=str(truth['founder']),
             minimum_cash=str(truth['minimum']),truth_margin=str(2*q),pilot_work=str(truth['work']),
             source_surplus=str(truth['source']),reserve_surplus=str(truth['reserve']))
    bonus=F(5,4)
    assert bonus>L and g-c>0 and 64>=bonus+c
    out['verifiable_field_alternative']=dict(bonus=str(bonus),worker_net=str(bonus-L),
                open_increment=str(V/2+g-c-bonus),successful_target_probability='1')
    assert V/2+g-c-bonus>advantage
    (ROOT/'selection.json').write_text(json.dumps(out,indent=2));print(out)
