"""Construct explicit compatible price orders attaining both extrema and check the decision replay."""
from study import *
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components
from itertools import permutations
data=rows('M',late);within=Counter();n=max(codes)+1
for a,b,m in data:
    if a!=b and binvalue(a)==binvalue(b):within[a,b]+=m
edges=list(within)
S=csr_matrix(([1]*len(edges),tuple(zip(*edges))),shape=(n,n))
_,cls=connected_components(S,directed=True,connection='strong')
comps=defaultdict(list)
for i,k in enumerate(cls):comps[k].append(i)
# Topological ordering, followed by exhaustive enumeration inside each cyclic component.
adj=defaultdict(set)
for a,b in edges:
    if cls[a]!=cls[b]:adj[cls[a]].add(cls[b])
pending=set(comps);order=[]
while pending:
    roots=pending-set().union(*(adj[c]&pending for c in pending));assert roots
    for c in sorted(roots):
        ids=comps[c]
        def score(seq):return sum(within[a,b] for i,a in enumerate(seq) for b in seq[i+1:])
        order.extend(max(permutations(ids),key=score))
    pending-=roots
def material(worst):
    # Higher constructed amount earlier in this ordering, and all lower catalog bands strictly cheaper.
    variations={};ranks={a:i for i,a in enumerate(order)}
    for band in range(4):
        members=sorted((i for i in codes if binvalue(i)==band),key=ranks.get,reverse=not worst)
        variations.update({a:(band,i) for i,a in enumerate(members)})
    return sum(m for a,b,m in data if variations[b]<variations[a])
lo,hi=material(True),material(False)
logged=json.loads(Path('results.json').read_text())
assert lo<=hi<=sum(m for a,b,m in data)
assert sum(logged['observed'].values())==sum(m for a,b,m in data)
print(json.dumps(dict(distinct_price_range=[lo,hi],allow_equal_range=[logged['observed']['lower'],hi],
                      max_component=max(map(len,comps.values())),within_count=sum(within.values())),indent=1))
