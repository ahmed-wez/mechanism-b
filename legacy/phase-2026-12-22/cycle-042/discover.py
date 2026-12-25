"""Qualify a workload tracer on public fixtures; search a new recipient directory."""
from fractions import Fraction as F
from itertools import product,combinations
from pathlib import Path
import json
from math import comb

root=Path(__file__).resolve().parent
modes={'source meter':0,'empty tray':0,'one spacer':1,'two spacers':2,'live ticket':3}

def trial(mode,spring,endpoint,pool):
    # Return (instrument indication, actual work landing in the worker queue).
    if mode=='source meter':return True,0
    engaged=endpoint in pool and modes[mode]>=spring
    return engaged,int(engaged and mode=='live ticket')

def commission():
    passed=[];counts={}
    for mode in modes:
        mistakes=work=tests=0
        for spring,endpoint,pool in product((1,2),(-1,0,1),[set(),{0},{1},{0,1}]):
            indicator,burden=trial(mode,spring,endpoint,pool)
            expected,_=trial('live ticket',spring,endpoint,pool)
            mistakes+=indicator!=expected;work+=burden;tests+=1
        counts[mode]=[tests,mistakes,work]
        if not mistakes:passed.append((work,modes[mode],mode))
    return min(passed)[2],counts

def capacity(q,h):
    return sum(comb(q,i) for i in range(min(q,h)+1))

def locate(n,h,observer):
    options=list(range(n))+[-1]  # null stays on the negative branch
    q=0
    while capacity(q,h)<len(options):q+=1
    history=[]
    while len(options)>1:
        size=min(len(options)-1,capacity(q-1,h-1))
        pool=options[:size]
        assert -1 not in pool and len(options)-size<=capacity(q-1,h)
        hit=observer(pool)
        history.append((len(pool),int(hit)))
        options=pool if hit else options[size:]
        q-=1;h-=int(hit)
    return options[0],history

def search_cost(n,limit,mode):
    totals=[0]*3; maxima=[0]*3;null=None
    for spring,endpoint in product((1,2),range(-1,n)):
        result,history=locate(n,limit,lambda pool: trial(mode,spring,endpoint,pool)[0])
        assert result==endpoint
        costs=[len(history),sum(s for s,_ in history),sum(hit for _,hit in history)]
        if endpoint==-1:null=costs
        totals=[a+b for a,b in zip(totals,costs)]
        maxima=list(map(max,zip(maxima,costs)))
    return dict(maxima=maxima,average=[str(F(x,2*(n+1))) for x in totals],null=null)

def run():
    learned,cal=commission()
    inherited=json.loads(json.dumps({'mode':learned}))['mode']
    rows={h:search_cost(31,h,inherited) for h in (1,2,3,5)}
    # A hidden higher spring requirement is indistinguishable from an empty directory.
    hidden_result,_=locate(31,5,lambda pool:trial(inherited,3,19,pool)[0])
    assert hidden_result==-1 and trial('live ticket',3,19,[19])==(True,1)
    # Single-recipient assumption can fail even under exact indications.
    failures=0
    for affected in combinations(range(31),2):
        result,_=locate(31,5,lambda pool:bool(set(pool).intersection(affected)))
        failures+=set([result])!=set(affected)
    return dict(commissioning=cal,procedure=inherited,frontier=rows,
                hidden_spring_result=hidden_result,two_recipient_incomplete=failures)
if __name__=='__main__':
    data=run()
    (root/'discover.json').write_text(json.dumps(data,indent=2)+'\n')
    print(data)
