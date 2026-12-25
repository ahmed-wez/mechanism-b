"""An inherited deployment packet distinguishes response prediction from a sourced decision rule."""
from study import *
methods=json.loads(Path('redesign.json').read_text())
menus=defaultdict(Counter)
for q,a,c,b,n in events:
    if q<'1999' and a!=b:menus[a][b]+=n
def construct(reference,private=False):
    return json.loads(json.dumps(dict(research=methods,contract=reference,private=private)))
def decide(model,a,cmd):
    pool=menus[a]
    if model['private']:return max(pool,key=lambda b:(binvalue(b),pool[b],-b),default=None)
    if model['contract'].get(cmd)=='strict_lower_band':
        pool=[b for b in pool if binvalue(b)<binvalue(a)]
        return max(pool,key=lambda b:(menus[a][b],-b),default=None)
    return None
correct=construct({'M':'strict_lower_band','S':'relative_quiet_uncertified'})
external=construct(correct['contract'])
redirected=construct(correct['contract'],True)
assert redirected['research']==external['research']==correct['research']
out={}
for m in ('M','S'):
    for label,model in [('corrected',correct),('external',external),('private',redirected)]:
        ctr=Counter()
        for a,b,n in rows(m,late):
            decision=decide(model,a,m);ctr['events']+=n;ctr['delivered']+=n*(decision is not None)
            if decision is not None and m=='M':ctr['lower']+=n*(binvalue(decision)<binvalue(a))
        out[str((m,label))]=ctr
print(json.dumps(out,indent=1))
