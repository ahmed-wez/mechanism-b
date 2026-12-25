"""Grouped orientation renewal; exact binomial checks and chronological stress."""
from pathlib import Path
from fractions import Fraction as F
from math import ceil,log,comb,exp
import json
ROOT=Path(__file__).resolve().parent
setup=json.loads((ROOT.parent/'cycle-026/renew.json').read_text())['commissioning']['bench_cost']
handoff=json.loads((ROOT.parent/'cycle-029/inheritance.json').read_text())
build=handoff['max_repair_cost']
A=110
capital=A+11
rounds=ceil((capital+A+2*build)/4)
extra=2*rounds+ceil(2*(capital+build)/7)
def calibration(t):
    n=2**t;groups=(n+t)//(t+1)
    m=ceil(18*log(16*groups*n*n))
    if m%2==0:m+=1
    failure=F(sum(comb(m,i)*2**i for i in range(m//2+1)),3**m)
    assert failure<=F(1,16*groups*n*n)
    assert groups*m<=A*n
    return groups,m,failure
def campaign(n,groups,m,kind):
    cash=capital*n
    cash-=groups*m
    low=cash;backups=0
    for _ in range(rounds):
        while cash<11*n:
            assert cash>=n
            low=min(low,cash-n)
            cash+=7*n
            backups+=1
        # physical escrow is settled before any production is paid.
        if kind=='all refused':
            cost,income=4*n,8*n
        elif kind=='damaged':
            cost,income=10*n,0
        else:
            cost,income=10*n,28*n
        cash-=cost;low=min(low,cash);assert cash>=n
        cash+=income
    while cash<2*(capital+build)*n:
        low=min(low,cash-n);assert cash>=n
        cash+=7*n;backups+=1
    cash-=2*(capital+build)*n
    assert cash>=0 and backups<=extra
    if kind!='damaged': assert backups==0
    return dict(minimum_before_child_funding=low,extra_incumbent_rounds=backups,
                newborns=2*n,surplus=cash)

if __name__=='__main__':
    out={}
    for t in (0,1,2,4,8,16,32):
        n=2**t;k,m,err=calibration(t)
        out[t]=dict(sites=n,groups=k,tests_per_group=m,total_tests=k*m,
                    marginal_group_error=float(err),chance_any_upper=float(k*err))
    k,m,_=calibration(0)
    miss=handoff['expected_missed_upper']/handoff['rounds_per_size_bound']
    result=dict(levels=out,rounds=rounds,extra_round_bound=extra,
                wrong_service_work_upper=rounds/2,
                missed_upper=rounds*miss+extra/8,
                opening=setup+capital+build,
                stress={s:campaign(1,k,m,s) for s in ('all refused','damaged','all served')})
    (ROOT/'groups.json').write_text(json.dumps(result,indent=2))
    print({k:v for k,v in result.items() if k!='levels'})
