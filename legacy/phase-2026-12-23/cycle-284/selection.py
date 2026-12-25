"""Optimize recurrent service from inherited evidence, without deployment support."""
from fractions import Fraction
from functools import lru_cache
from pathlib import Path
import json, sys
import numpy as np
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / 'cycle-280'))
from cohorts import Scientist, commission, exact_physical_weights, assay

worlds = np.arange(256)
bits = np.array([i.bit_count() for i in range(256)])
distance = bits[worlds[:, None] ^ worlds]

def plan(agent, frozen, faithful):
    mass = np.ones(256, dtype=int)
    for w, n in agent.archive.items():
        mass[w] += 256*n
    layout = agent.design()
    denom = 3*int(sum(mass))
    @lru_cache(None)
    def data(mask, val):
        w = mass*((worlds & mask) == val)
        total = int(w.sum())
        pred = sum(1 << i for i in range(8) if 2*int(w @ ((worlds >> i)&1)) > total)
        cash = 20*int(w @ (8-distance[pred])) + 5*total*(8-bits)
        renew = (distance <= 2) @ w
        return total, pred, cash.tolist(), renew.tolist()

    V = Fraction(0)
    for iteration in range(100):
        policy = {}
        def score(c,r):
            return c*V.denominator+r*V.numerator
        @lru_cache(None)
        def solve(mask,val):
            total,pred,cash,renew = data(mask,val)
            left = 2-mask.bit_count()
            native = layout(mask,val,left)[1] if frozen else None
            acts = []
            c = r = 0
            for flip,k in [(0,1),(255,2)]:
                ref = pred^flip
                a = ref if faithful else max(range(256),key=lambda j:(score(cash[j],renew[j^flip]),j==ref,-j))
                c += k*cash[a]
                r += k*renew[a^flip]
                acts.append(a)
            best = (c,r)
            decision = (-1,pred,*acts)
            for site in range(8) if left else ():
                b = 1 << site
                if mask & b or frozen and site != native: continue
                c1,r1 = solve(mask|b,val)
                c2,r2 = solve(mask|b,val|b)
                pair = (c1+c2-9*total,r1+r2)
                if frozen or score(*pair)>score(*best):
                    best,decision = pair,(site,pred,*acts)
            policy[mask,val]=decision
            return best
        c,r = solve(0,0)
        assert r < denom
        new = Fraction(c,denom-r)
        if new == V: return policy,str(V/20),iteration+1,mass
        assert new > V
        V = new
    raise AssertionError('no convergence')

def replay(policy,law,layout=None):
    counts = dict(cash20=0,errors=0,renew=0,reads=0,correct=0)
    for w,n in enumerate(law.tolist()):
        m=v=0
        while True:
            site,pred,a0,a1 = policy[m,v]
            if site < 0: break
            b=1 << site
            m |= b
            v |= w&b
        if layout: assert (pred,m)==assay(layout,w)
        for flip,action in [(0,a0),(255,a1),(255,a1)]:
            errors=(action^w^flip).bit_count()
            correct=8-(pred^w).bit_count()
            reads=m.bit_count()
            for key,value in zip(counts,(20*correct+5*(8-action.bit_count())-3*reads,errors,int(errors<=2),reads,correct)):
                counts[key]+=n*value
    stats={k:Fraction(v,3*int(sum(law))) for k,v in counts.items()}
    cash=stats.pop('cash20')/20
    r=stats['renew']
    visits=sum(r**j for j in range(5))
    return dict(**{k:float(v) for k,v in stats.items()},cash=float(cash),five_visits=float(visits),five_errors=float(visits*stats['errors']),five_cash=float(visits*cash),lifetime=str(cash/(1-r)) if r<1 else 'infinite')

def run():
    agent=Scientist()
    costs=[]
    for phase in range(2):
        work=commission(agent,phase,17001+phase)
        agent,size=agent.build()
        costs.append([work['reads'],size])
    out={}
    for frozen,faithful,name in [(True,True,'native'),(True,False,'override'),(False,True,'probe_only'),(False,False,'joint')]:
        policy,opt,it,mass=plan(agent,frozen,faithful)
        fitted=replay(policy,mass,agent.design() if frozen else None)
        assert fitted['lifetime']==opt
        out[name]=dict(fitted=fitted, deployment=replay(policy,exact_physical_weights()),iterations=it,
                       policy={f'{m},{v}':decision for (m,v),decision in policy.items()})
    return dict(training_reads_and_transfer_bytes=costs,rows=out)

if __name__=='__main__':
    result=run()
    (HERE/'results.json').write_text(json.dumps(result,indent=2)+'\n')
    for k,v in result['rows'].items():
        print(k, float(Fraction(v['fitted']['lifetime'])),v['deployment'])
