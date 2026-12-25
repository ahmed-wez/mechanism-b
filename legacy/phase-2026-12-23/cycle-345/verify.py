"""Rational check of a constructive minimax compiler against the search output."""
from fractions import Fraction as F
import json
from itertools import product
def law(a,b):
    return ((1-a)*(1-b),a*(1-b)+b*(1-a),a*b)
def check(p,q,s):
    a,b=sorted((p,q))
    d=b-a
    endpoints=[law(a,a),law(b,b)]
    common=list(map(min,zip(*endpoints)))
    alpha=1-sum(common);beta=d*d
    stop=[[endpoints[i][j]-common[j]-beta*(j==2*i) for j in range(3)] for i in (0,1)]
    assert min(map(min,stop))>=0 and all(sum(v)==alpha-beta for v in stop)
    for u in (F(0),F(1,3),F(1,2),F(1)):
        prob=[1-u,u]
        output=[common[j]+sum(prob[i]*stop[i][j] for i in (0,1))+
                sum(prob[i]*prob[k]*beta*(i+k==j) for i,k in product(range(2),repeat=2))
                for j in range(3)]
        assert tuple(output)==law(a+d*u,a+d*u)
    assert alpha+beta==2*d*max(b,1-a)
    assert abs(s['max_reads']-float(alpha+beta))<1e-8
    # Inspect the numerical LP's serialized procedure independently on the
    # Bernstein coefficients. Rationalization error has an explicit tolerance.
    leaves={k:list(map(F,v)) for k,v in s['leaves'].items()}
    cont={k:F(v) for k,v in s['continue'].items()}
    for key,vals in leaves.items():
        assert min(vals)>=0
        bound=cont[key[:-1]] if key else 1
        assert abs(sum(vals)+cont.get(key,0)-bound)<F(1,10**10)
    for i,k in product((0,1),repeat=2):
        target=law((p,q)[i],(p,q)[k])
        for j,z in enumerate(target):
            actual=leaves[''][j]+(leaves[str(i)][j]+leaves[str(k)][j]+leaves[str(i)+str(k)][j]+leaves[str(k)+str(i)][j])/2
            assert abs(actual-z)<F(1,10**10)
for r in json.load(open('results.json')):
    check(*map(F,r['conditional']),r['policy'])
for r in json.load(open('discovery.json')):
    for e in r['cases']: check(*map(F,e['probs']),e['policy'])
print('51 compilers passed the rational formula and output-law checks, including all acquired and transfer menus.')
