"""Audit which inherited observations can distinguish ecological rules."""
from habitat import base,exact_physical_weights,TABLES
import json,math
from fractions import Fraction as F

def viability(us,hs):
    births=sum(us); damage=max(hs)
    return dict(shared=births*(1-damage),local=sum(x*(1-y) for x,y in zip(us,hs)),
                refuge=births if not damage else int(births>0))
def analyze(pair,routing,truth,competitor,only_children):
    law=exact_physical_weights();n=int(sum(law));unmarked=[0,0,0];diagnostic=0
    for w,m in enumerate(law):
        if not m:continue
        actions=routing(w)
        us=[(w>>(2*a-2))&1 if a else 0 for a in actions]
        hs=[(w>>pair[a-1])&1 if a else 0 for a in actions]
        counts=viability(us,hs);k=counts[truth]
        if counts[truth]!=counts[competitor] and (not only_children or k>0):diagnostic+=int(m)
        else:unmarked[k]+=int(m)
    if not diagnostic:ever=0
    else:
        a,b,c=[x/n for x in unmarked];s=2*a/(1-b+math.sqrt((1-b)**2-4*a*c))
        assert abs(s-(a+b*s+c*s*s))<1e-10;ever=1-s
    return dict(per_family=str(F(diagnostic,n)),somewhere_in_tree=ever)
if __name__=='__main__':
    source=json.loads((base.parent/'cycle-376/results.json').read_text())['learned']['all']['rows']
    pooled=json.loads((base.parent/'cycle-376/pooled.json').read_text())
    results=[]
    for row,old in zip(source,pooled):
        pair=row['pair'];plans=row['favorable']['plans'];tree=old['favorable']['tree']
        def isolated(w):return [b if i>=0 and (w>>i)&1 else a for i,a,b in plans]
        def shared(w):
            t=tree
            while t[0]=='read':t=t[2+((w>>t[1])&1)]
            return t[1:]
        for policy,f in [('learned_isolated',isolated),('pooled',shared)]:
            for truth,other in [('shared','local'),('local','shared'),('shared','refuge')]:
                results.append(dict(pair=pair,policy=policy,truth=truth,other=other,
                    inherited=analyze(pair,f,truth,other,True),archived=analyze(pair,f,truth,other,False)))
    print(json.dumps(results,indent=1))
