"""Acquisition when one qualification safely orients a batch of new products."""
from fractions import Fraction as F
from itertools import product
from math import factorial, sqrt
from pathlib import Path
import json

def envelope(d):
    if d==1:
        return dict(relaxed_missing=23/32,posted_missing=0.75)
    # Stable root of a^2 - d*a + d/2 - 1/3 = 0
    cutoff=(d-2/3)/(d+sqrt(d*d-2*d+4/3))
    assert abs(cutoff*cutoff-d*cutoff+d/2-1/3)<1e-10
    return dict(relaxed_missing=0.5+cutoff,posted_missing=1)

def wallet_demo(stakes, heavy, values_visible, available_after, kind, side_copy=False):
    # One installed instrument is sufficient for all jobs. Calibration is a
    # contracted performance lot, paid BEFORE outcomes. Never borrow proceeds.
    founder=F(3); seller=F(1); worker_cost=F(3,4); low=founder
    if side_copy:founder-=F(1,4)
    d=min(len(stakes),available_after)
    value=sum(stakes[:d])
    if not values_visible:value=F(d,2)
    purchase=(value>=1 or kind in ('H','A','C'))
    seller_accepts=1>=worker_cost
    anchored=purchase and seller_accepts
    if anchored:
        founder-=1; seller+=1
        seller-=worker_cost
    low=min(low,founder); work=wrong=side_burden=0
    for i,v in enumerate(stakes):
        known=anchored or i>=d
        routed=(1-heavy) if known else 0
        error=(routed==heavy)
        founder-=2*v*error;low=min(low,founder)
        assert low>=0 and seller>=0
        founder+=2;wrong+=error;work+=1+4*error
        if side_copy and known and heavy==1:
            founder+=1;side_burden+=4
    return dict(purchase=anchored,closing=str(founder),lowest=str(low),seller=str(seller),
                wrong=wrong,work=work,side_work=side_burden)

def exact_small_grid(n):
    # Exhaust all d=3 stake triples in a midpoint discretization. Ground
    # truth comes from both physical service branches, not a supplied mean loss.
    grid=[F(2*j+1,2*n) for j in range(n)]
    stats={}
    for label,worlds in [('shared',[(v,)*3 for v in grid]),('independent',product(grid,repeat=3))]:
        worlds=list(worlds)
        for d in (1,3):
            total=F(0);err=F(0)
            for vals in worlds:
                for heavy in (0,1):
                    row=wallet_demo(vals,heavy,True,d,'cash')
                    total+=int(row['purchase'])
                    err+=row['wrong']
            denom=2*len(worlds)
            stats[label+str(d)]=dict(buy=str(total/denom),wrong=str(err/denom))
    return stats

if __name__=='__main__':
    records={d:dict(common=envelope(d),independent_posted_1_expected_missing=str(F(d,factorial(d)))) for d in (1,2,4,8,16,32)}
    stakes=(F(1,8),)*4
    demos={k:wallet_demo(stakes,0,True,4,k) for k in ('H','A','C','cash')}
    assert demos['A']==demos['H']==demos['C'] and not demos['cash']['purchase']
    demos['copy']=wallet_demo((F(1,2),)*4,1,True,4,'cash',True)
    grid=exact_small_grid(16)
    out=dict(bounds=records,ledgers=demos,discrete_grid=grid)
    Path(__file__).with_suffix('.json').write_text(json.dumps(out,indent=2))
    print(records,grid,demos)
