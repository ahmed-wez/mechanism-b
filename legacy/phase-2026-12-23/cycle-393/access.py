"""Sharp one-step evidence-access bounds for matched policies under consistency of the display."""
from study import *
import tarfile,zipfile,io,sys
from itertools import product
z=zipfile.ZipFile(sys.argv[1]);archive=tarfile.open(fileobj=io.BytesIO(z.read('entree_data.tar.gz')))
menus=defaultdict(Counter)
for q,a,c,b,n in events:
    if q<'1999' and a!=b:menus[a][b]+=n
results={}; counts=Counter(); totals=Counter()
for name in archive.getnames():
    if 'session.1999-' not in name:continue
    for line in archive.extractfile(name).read().decode('latin1').splitlines():
        ops=line.split('\t')[3:]
        for x,y in zip(ops,ops[1:]):
            if not x.endswith('M') or y=='-1':continue
            a=int(x[:-1]);b=int(y.rstrip('LMNOPQRST'));pool=menus[a]
            if not pool:continue
            # Did the writer issue a directional critique on the resulting displayed item?
            obs=int(y[-1] in 'MNPQRST');counts['events']+=1;counts['observed_critique']+=obs
            permitted=[c for c in pool if binvalue(c)<binvalue(a)]
            safe=max(permitted,key=lambda c:(pool[c],-c),default=None)
            hybrid=max(permitted,key=lambda c:(binvalue(c),pool[c],-c),default=None)
            cash=max(pool,key=lambda c:(binvalue(c),pool[c],-c))
            for label,other in [('external',safe),('hybrid',hybrid),('private',cash)]:
                def support(i):
                    return [0] if i is None else [obs] if i==b else [0,1]
                diffs=[0] if safe==other else [h-p for h,p in product(support(safe),support(other))]
                totals[label,'lower']+=min(diffs);totals[label,'upper']+=max(diffs)
                totals[label,'same']+=safe==other
            counts['H_matches']+=safe==b;counts['P_matches']+=cash==b
print(json.dumps(dict(observations=counts,contrasts={label:{k:totals[label,k] for k in ('lower','upper','same')} for label in ['external','hybrid','private']}),indent=1))
