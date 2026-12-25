"""Enumerate full paths rather than revisiting value-update algebra."""
from itertools import product
from fractions import Fraction as F
import json
r=json.load(open('updates.json'));n=0
for case in r:
    ph=F(case['parent_phi']);dr=F(case['drift'])
    for item in case['updates']:
        f=item['fork'];mode=item['mode']
        expected=-ph*int(f) if mode=='per_edge' else dr if mode=='refit_without_settlement' else 0
        assert F(item['centered_error'])==expected
        n+=item['steps']
record=json.load(open('results.json'))
for job in record['jobs']:
    for role,index in [('H',0),('P',1)]:
        p=job['roles'][role];s=p['shared'];f=p['special']
        assert abs(p['edge_special_minus_shared']-(f['valid'][index]-s['valid'][index]-p['learned_gain_potential']))<1e-12
# An independent whole-tree sum: two generations with one to three descendants.
trees=0
for k in (1,2,3):
    for widths in product((1,2,3),repeat=k):
        children=[list(range(1,k+1))]+[[] for _ in range(k)]
        for i,w in enumerate(widths,1):
            children[i]=list(range(len(children),len(children)+w))
            children.extend([] for _ in range(w))
        phi=[F((i%5)-2,3) for i in range(len(children))]
        for mode in (False,True):
            total=sum(sum(phi[c] for c in cs)-(max(1,len(cs)) if mode else 1)*phi[i] for i,cs in enumerate(children))
            loss=sum((len(cs)-1)*phi[i] for i,cs in enumerate(children) if cs)
            assert total==-phi[0]-(loss if mode else 0)
        trees+=1
print(f'Checked {n} centered update comparisons and {trees} complete tree topologies under two accounting rules.')
