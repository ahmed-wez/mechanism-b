"""Optimal upstream comparison experiment and deployment on archived scientific axes."""
from pathlib import Path
import json,math
import numpy as np
from scipy.stats import binom
HERE=Path(__file__).resolve().parent
records=json.loads((HERE.parent/'cycle-449'/'descendants.json').read_text())
def error(m,bias):
    p=(1+bias)/2
    return binom.cdf((m-1)//2,m,p)+(binom.pmf(m//2,m,p)/2 if m%2==0 else 0)
def minimum(bias):
    hi=1
    while error(2*hi-1,bias)>.05:hi*=2
    lo=1
    while lo<hi:
        mid=(lo+hi)//2
        if error(2*mid-1,bias)<=.05:hi=mid
        else:lo=mid+1
    return 2*lo-1
def run():
    for n in (4,8,12):
        print('n, minimum fixed query count for k=1,2,4,n',n,
            [minimum(.5*2**(1-math.ceil(n/k))) for k in (1,2,4,n)])
    rng=np.random.default_rng(450); budget=31;result=[]
    # Every child uses the actual compiled four-port orientation from T2-449.
    # Paired uniforms for fair finite-data comparison. The sign is withheld.
    for index,r in enumerate(records):
        axis=r['axes']['inherit']
        c=np.cos(axis-4*r['theta'])
        for truth in (-1,1):
            coins=rng.random(budget)
            for k in (1,2,4):
                a=2**(1-math.ceil(4/k))
                count=int(np.count_nonzero(coins<(1+.5*a*c*truth)/2))
                # Estimate signed coherence directly; no true angle in decision code.
                est=float(np.clip((2*count/budget-1)/(.5*a),-1,1))
                choices=[int(.25+polarity*est>=0) for polarity in (-1,1)]
                util=sum(act*(.25+pol*truth*c)/2 for pol,act in zip((-1,1),choices))
                harm=sum(act*max(-pol*truth*c,0)/2 for pol,act in zip((-1,1),choices))
                ideal=sum(max(.25+pol*truth*c,0)/2 for pol in (-1,1))
                result.append(dict(record=index,truth=truth,k=k,count=count,estimate=est,
                    actions=choices,harm=harm,regret=ideal-util,private=.25*sum(choices)/2))
    for k in (1,2,4):
        rows=[r for r in result if r['k']==k]
        print(k,'mean commissioned regret, adverse exposure, founder return',
              [np.mean([r[m] for r in rows]) for m in ('regret','harm','private')])
    print('always serve adverse exposure',np.mean([abs(np.cos(r['axes']['inherit']-4*r['theta']))/2 for r in records]))
    (HERE/'replay.json').write_text(json.dumps(result))
if __name__=='__main__':run()
