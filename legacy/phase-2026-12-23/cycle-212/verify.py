"""Independent enumeration of menus, participant bootstrap, direct-report ranges."""
from pathlib import Path
import itertools,json,sys,zipfile
import numpy as np
p=Path(__file__).parent
with zipfile.ZipFile(sys.argv[1]) as f:
    def load(k):
        name=next(n for n in f.namelist() if n.endswith(k+'.5000.10.order'))
        return np.loadtxt(f.open(name),skiprows=1,dtype=int)[:,2:]
    a,b=load('3a'),load('3b')
    costs=np.array([float(line.split(b'\t')[7]) for line in f.read(next(n for n in f.namelist() if n.endswith('.idata'))).splitlines()][:10])
v=json.loads((p/'results.json').read_text())
assert len(set(costs))==10
beta=v['beta']; records=[]; ties=0
for i in np.random.default_rng(212).permutation(len(b))[2500:]:
    first=[int(x) for x in a[i] if x in b[i]]
    if len(first)<2:continue
    second=sorted(first,key=list(b[i]).index)
    w={x:np.exp(-beta*j) for j,x in enumerate(first)}
    entry=np.zeros(8)
    for d in first:
        cheap=sorted([x for x in first if costs[x]<costs[d]],key=costs.__getitem__)
        sets=[(d,)+s for j in range(len(cheap)+1) for s in itertools.combinations(cheap,j)]
        def select(learn,k):
            def mean(s):
                q=[w[x] if learn else 1 for x in s]
                return np.average([costs[x] for x in s],weights=q)
            return min((s for s in sets if len(s)<=k),key=mean)
        def saved(s):
            return costs[d]-costs[min(s,key=second.index)]
        val=saved(select(True,10))
        entry+=[1,val,saved(select(False,10)),saved((d,*cheap)),saved(select(True,2)),saved(select(True,3)),
                costs[d]-min(costs[x] for x in second[:second.index(d)+1]),int(min(second[:second.index(d)+1],key=costs.__getitem__)!=min((d,*cheap),key=second.index))]
    records.append(entry)
r=np.array(records)
total=r.sum(0)
assert np.isclose(total[1]/total[0],v['metrics']['learned_menu'][0])
assert int(total[7])==v['profitable_misreports']
# Symbolic domains up to six items. Every report is available, for each default.
for k in range(2,7):
    orders=list(itertools.permutations(range(k)))
    for d in range(k):
        reachable={min(o[:o.index(d)+1]) for o in orders}
        assert reachable==set(range(d+1))
rng=np.random.default_rng(212)
draws=[]
for _ in range(3000):
    t=r[rng.integers(len(r),size=len(r))].sum(0)
    draws.append([(t[1]-t[j])/t[0] for j in [2,3]])
out=dict(savings_per_menu=dict(zip(('learned','uniform','all_cheap','learned_one_comparison','learned_two_comparisons','verified'),total[1:7]/total[0])),
    paired_intervals=np.quantile(draws,[.025,.975],axis=0).T.tolist(),cases=int(total[0]),bootstrap_people=len(r))
(p/'check.json').write_text(json.dumps(out,indent=2)+'\n')
print(out)
