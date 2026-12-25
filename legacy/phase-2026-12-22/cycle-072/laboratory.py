"""Acquire a fork diagnostic, replay it on a different cohort, and select a paid timely test."""
from fractions import Fraction as F
from itertools import product
from pathlib import Path
from functools import lru_cache
import json
from orders import words,service
from market import produce,beta
def missed(mass,abundant):
    branch=[[mass[(abundant,j,k)] for k in range(2)] for j in range(2)]
    return min(sum(branch[0]),sum(branch[1]),sum(min(row) for row in branch))
def learn():
    # Search the possible first-stage labels against controlled single-prefix cohorts.
    mapping={}
    for a,b in ((1,2),(2,1)):
        for d in range(2):
            cohort=tuple(w for w in words if w[0]==d)
            if service(a,b,cohort)<1:mapping[str((a,b))]=d
    method=Path(__file__).with_name('fork-method.json')
    method.write_text(json.dumps(dict(first_stage=mapping,branches=['dedicate A','dedicate B','defer and infer final grade']),indent=2)+'\n')
    mapping=json.loads(method.read_text())['first_stage']
    checks=0
    for mask in range(1,256):
        # New, nonuniform cohorts, distinct from the four-word calibration trials.
        cohort=tuple(w for i,w in enumerate(words) if mask>>i&1 for _ in range(1+(3*i+mask)%5))
        mass={w:F(cohort.count(w),len(cohort)) for w in words}
        for a,b in ((1,2),(2,1)):
            assert 1-missed(mass,mapping[str((a,b))])==service(a,b,cohort)
            checks+=1
    return dict(checks=checks,mapping=mapping)
@lru_cache(None)
def timely(a,b,prize,fee):
    # Choose whether to read the middle design after the genuine first order arrives,
    # but before committing the first replenishment. Pay even on an unfavorable reading.
    cash=success=use=F(0)
    for i in range(2):
        cohort=tuple(w for w in words if w[0]==i)
        plain=produce(a,b,cohort,prize)
        reads=[produce(a,b,tuple(w for w in cohort if w[1]==j),prize) for j in range(2)]
        paid=(sum(z[0] for z in reads)/2-fee,sum(z[1] for z in reads)/2)
        take=paid>plain
        c,p=paid if take else plain
        cash+=c/2;success+=p/2;use+=F(take,2)
    return cash,success,use
def main():
    return dict(acquired=learn(),selective=[
        dict(stock=list(s),result=list(map(str,timely(*s,16,F(1,8))))) for s in ((1,2),(2,1),(2,2))])
if __name__=='__main__':print(json.dumps(main(),indent=2))
