"""Exact integer reimplementation of assay design and scalar service scoring."""
from functools import lru_cache
from fractions import Fraction
from collections import Counter
from pathlib import Path
import json
from curation import Scientist,commission,exact_physical_weights,HERE
agent=Scientist()
for phase in range(2):
    commission(agent,phase,17001+phase)
    agent,_=agent.build()
base=[1+256*agent.archive.get(w,0) for w in range(256)]
deploy=exact_physical_weights().tolist()
data=json.loads((HERE/'results.json').read_text())
direct=json.loads((HERE.parent/'cycle-284/results.json').read_text())['rows']['probe_only']['policy']
def trace(tree,w):
    m=v=0
    while True:
        _,site,p=tree(m,v)
        if site<0:return m,p
        bit=1<<site
        m|=bit;v|=w&bit
def direct_tree(m,v):
    site,p,*_=direct[f'{m},{v}']
    return 0,site,p
for row in data['rows']:
    mass=base.copy()
    for w in row['omit']:mass[w]-=256
    @lru_cache(None)
    def tree(m,v):
        ws=[w for w in range(256) if (w&m)==v]
        total=sum(mass[w] for w in ws)
        one=[sum(mass[w] for w in ws if w&(1<<i)) for i in range(8)]
        p=sum(1<<i for i,a in enumerate(one) if 2*a>total)
        best=20*sum(max(a,total-a) for a in one)
        site=-1
        if m.bit_count()<2:
            for i in range(8):
                b=1<<i
                if b&m:continue
                score=tree(m|b,v)[0]+tree(m|b,v|b)[0]-3*total
                if score>best:site,best=i,score
        return best,site,p
    decisions=[trace(tree,w) for w in range(256)]
    if row['omit']==[51,170]:
        print('direct planner mask and forecast matches:',sum(d==trace(direct_tree,w) for w,d in enumerate(decisions)))
    for name,law in [('fit',base),('deploy',deploy)]:
        c=f=h=0
        for w,(m,p) in enumerate(decisions):
            for polarity in (0,255,255):
                a=p^polarity;e=(a^w^polarity).bit_count()
                c+=law[w]*(20*(8-(p^w).bit_count())+5*(8-a.bit_count())-3*m.bit_count())
                f+=law[w]*(e>2);h+=law[w]*e
        assert Fraction(c,20*f)==Fraction(row[name]['lifetime'])
        assert Fraction(h,3*sum(law))==Fraction(row[name]['errors'])
print('verified',len(data['rows']),'builds')
for phase in (0,2):
    def cases(role):
        return [r for r in data['updates'] if r['role']==role and r['phase']==phase]
    c=cases('intact');p=cases('founder')
    for key in ('errors','lifetime'):
        delta=[float(Fraction(b['deploy'][key])-Fraction(a['deploy'][key])) for a,b in zip(c,p)]
        print(phase,key,sum(delta)/len(delta),Counter((x>0)-(x<0) for x in delta))
    print('read cost delta',sum(b['reads']-a['reads'] for a,b in zip(c,p))/len(p))
