"""Independent game LP, exact certificates, pathwise liquidity and stress cases."""
from study import *
from math import comb
import numpy as np
from scipy.optimize import linprog
def solve(net,pooled=True):
    names=sorted(set(y for pair in net.chain.values() for y in (pair if pooled else pair[:1])))
    menus=list(combinations(names,2))
    # Compare realized counter vectors directly; do not read compiled cover.
    null,_=net.batch()
    masks=[[int(any(net.batch(i)[0][loc]!=null[loc] for loc in m)) for i in net.outlets] for m in menus]
    M=np.array(masks)
    c=[0]*len(menus)+[-1]
    lp=linprog(c,A_ub=np.column_stack((-M.T,np.ones(len(net.outlets)))),
               b_ub=np.zeros(len(net.outlets)),A_eq=[[1]*len(menus)+[0]],b_eq=[1],bounds=(0,1))
    assert lp.success
    # Uniform target gives an exact dual upper bound; hidden case's last target
    # alone upper-bounds every observer lottery by zero.
    upper=F(max(map(sum,masks)),len(net.outlets)) if not net.hidden else F(0)
    assert abs(lp.x[-1]-float(upper))<1e-8
    return str(upper)
def audit_rows(run):
    cash=F(560)-20*int('build private copy' in run['founder_cost'])
    worst=minimum=cash
    for row in run['rows']:
        cash-=6;worst-=6
        n=row['n'];i=row['short']
        p=F(row['coverage'][i]) if i is not None else F(0)
        dist={k:F(comb(64,k))*p**k*(1-p)**(64-k) for k in range(65)}
        assert sum(dist.values())==1
        cash+=64*(n+3*int(i is not None))-8*sum(k*v for k,v in dist.items())
        for _ in range(64):
            worst-=2*n+8+4*n-3*int(i is not None);minimum=min(worst,minimum)
            worst+=7*n+8*int(p==0)
    assert minimum>=0
    if 'build private copy' in run['founder_cost']:cash+=29
    return dict(expected_terminal=str(cash),worst_prefix=str(minimum))
if __name__=='__main__':
    runs=json.loads((root/'result.json').read_text())
    vals=[(n,solve(Network(n,k),False),solve(Network(n,k))) for n,k in ((4,1),(8,2),(12,3))]
    assert vals==[(4,'1/2','1/2'),(8,'1/4','1/2'),(12,'1/6','1/2')]
    vals.append(('hidden',solve(Network(12,3,True))))
    ledger={k:audit_rows(v) for k,v in runs.items()}
    assert F(ledger['single']['expected_terminal'])-F(ledger['cash']['expected_terminal'])==F(512,3)
    assert F(ledger['copy']['expected_terminal'])==F(ledger['B']['expected_terminal'])+9
    # Same publicly observed rare case under direct versus uninformative signals:
    # declining gains can be covered by a finite lottery even at countably many sites.
    checks=dict(lp=vals,independent_founder_ledger=ledger,lab_end={k:v['lab'] for k,v in runs.items()},
                total_research_work=sum(x['research_work'] for x in runs['B']['rows']),
                total_normal_service_work=sum(x['normal_work'] for x in runs['B']['rows']))
    (root/'audit.json').write_text(json.dumps(checks,indent=2))
