"""Construct the best alternative investigation alongside an exact fallback."""
from functools import lru_cache
from itertools import product
from fractions import Fraction as F
from handoff import P,Y,worlds,train,test,execute
import json
old_private,fallback=json.loads((P/'rules.json').read_text())
@lru_cache(None)
def leaves(frozens,goal):
    amounts=Y if goal=='recipient' else tuple(1000-y for y in Y)
    vals=[sum(train.get(w,0)*worlds[w][i]*amounts[i] for w in frozens) for i in range(8)]
    return max(vals),{'offer':vals.index(max(vals))}
def after_first(i,g):
    subs=[];value=0
    for b in (0,1):
        pool=tuple(w for w in range(256) if worlds[w][i]==b)
        best=leaves(pool,g)
        for j in range(8):
            if i==j:continue
            children=[leaves(tuple(w for w in pool if worlds[w][j]==c),g) for c in (0,1)]
            v=sum(t[0] for t in children)
            if v>best[0]:best=(v,{'q':j,'next':[t[1] for t in children]})
        value+=best[0];subs.append(best[1])
    return value,{'q':i,'next':subs}
def permits(i):
    for b in (0,1):
        pool=[w for w in range(256) if worlds[w][i]==b]
        if not any(all(len({execute(fallback,w)[0] for w in pool if worlds[w][j]==c})<=1 for c in (0,1)) for j in range(8)):
            return False
    return True
def stats(tree,weights):
    result=[0,0,0]
    for w,n in weights.items():
        j=execute(tree,w)[0];yes=worlds[w][j]
        for i,v in enumerate(((1000-Y[j])*yes,Y[j]*yes,yes)):result[i]+=n*v
    return [str(F(v,sum(weights.values()))) for v in result]
rows=[]
for i in range(8):
    priv=after_first(i,'founder')[1];human=after_first(i,'recipient')[1]
    rows.append({'first':Y[i],'preserves':permits(i),'cash':stats(priv,test),'recipient':stats(human,test),
                 'private_tree':priv,'recipient_tree':human})
allowed=[i for i in range(8) if permits(i)]
out={'fixed_root_results':rows,'fallback':stats(fallback,test),'original_private':stats(old_private,test)}
for i in allowed:
    priv=rows[i]['private_tree']
    out['disagreement']=sum(n for w,n in test.items() if execute(priv,w)[0]!=execute(fallback,w)[0])
    out['versus_old_private']=sum(n for w,n in test.items() if execute(priv,w)[0]!=execute(old_private,w)[0])
(P/'redesign.json').write_text(json.dumps(out,indent=2)+'\n')
for i in allowed:print(i,rows[i]['cash'],rows[i]['private_tree'],out['fallback'],out['disagreement'])
