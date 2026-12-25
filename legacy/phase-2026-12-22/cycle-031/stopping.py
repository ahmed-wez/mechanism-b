"""Private sequential stopping under one shared error per expanding cohort."""
from fractions import Fraction as F
from pathlib import Path
import json
ROOT=Path(__file__).resolve().parent

def risk(b,M):
    error=F(1,1+2**b)
    samples=3*b*(1-2*error)
    return samples+M*error,error,samples

def threshold(M):
    b=0
    while M>6*b+3*(2**(b+1)+1-F(1,2**b)):b+=1
    return b

def cap(M,H):
    # Sufficient statistic j is log posterior odds in base two. Last chance
    # forces a MAP decision. The output is exact expected cost, error, tests.
    rows={}
    for t in reversed(range(H+1)):
        nxt={}
        for j in range(-t,t+1,2):
            odds=F(2)**j
            err=min(1,odds)/(1+odds)
            stop=(M*err,err,F(0))
            if t==H:nxt[j]=stop;continue
            up=(2*odds+1)/(3*(1+odds))
            more=[up*rows[j+1][i]+(1-up)*rows[j-1][i] for i in range(3)]
            more[0]+=1;more[2]+=1
            nxt[j]=min((stop,tuple(more)),key=lambda r:(r[0],r[2]))
        rows=nxt
    return rows[0]

if __name__=='__main__':
    examples={}
    for t in (0,1,4,8,16,32,64):
        n=2**t;M=4*n;b=threshold(M);cost,e,s=risk(b,M)
        assert cost==min(risk(j,M)[0] for j in range(b+5))
        examples[t]=dict(sites=n,threshold=b,mean_tests=float(s),error=float(e),
                         expected_wrong=float(n*e),expected_harm=float(M*e))
    finite={}
    for M,H in ((4,24),(16,24),(64,48),(256,96)):
        loss,e,s=cap(M,H);b=threshold(M)
        assert loss>=risk(b,M)[0] and loss==s+M*e
        finite[M]=dict(credits=H,optimal_risk=float(loss),error=float(e),work=float(s))
    summary=dict(unlimited=examples,hard_cap=finite)
    (ROOT/'stopping.json').write_text(json.dumps(summary,indent=2))
    print(examples,finite)
