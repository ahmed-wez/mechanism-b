"""Exhaustively evaluate all ordered interval splits independently of training DP."""
from itertools import product
import json,sys
from pathlib import Path
import numpy as np
import locus as model
folder=Path(sys.argv[1])
ds=[model.load(folder,f[0])[0] for f in model.FILES]
record=json.loads((model.HERE/'results.json').read_text())['runs']
checks=0
for i,(train,dest) in enumerate([ds,ds[::-1]],1):
    for side in ['Plaintiff','Defendant']:
        rec=record[f'{i}/{side}']
        people=train[train.condition==side]
        t=model.orient(people.settlement_accept.to_numpy(),side)
        sig=model.orient(people.projected_outcome.to_numpy(),side)
        groups=np.searchsorted(np.unique(np.quantile(sig,[.25,.5,.75])),sig)
        opposite=dest[dest.condition!=side].sort_values('id')
        for epoch,source in [('birth',train[train.condition!=side]),('revision',opposite.iloc[::2])]:
            offers=model.orient(source.settlement_offer.to_numpy(),side)
            labels=sorted(set(map(int,np.quantile(offers,np.linspace(0,1,17),method='nearest')))|{100000})
            cash=model.market(offers,side)
            for obj,name in enumerate(['private','beneficiary','service']):
                for end in ['private','beneficiary']:
                    trees=rec['plans'][f'{epoch}/{name}/{end}']
                    utility={q:cash(q,end)[obj] for q in labels}
                    for g,tree in enumerate(trees):
                        sample=t[groups==g]
                        # Precompute interval mass times best certified leaf utility.
                        def leaf(l,h):return ((l<sample)&(sample<=h)).sum()*utility[h]
                        parts={(l,h):leaf(l,h) for l in [-1]+labels for h in labels if l<=h}
                        maximum=parts[-1,100000]
                        for root in labels[:-1]:
                            for left,right in product([q for q in labels if q<=root],
                                                      [q for q in labels if q>root]):
                                value=(parts[-1,left]+parts[left,root]+parts[root,right]+parts[right,100000])
                                maximum=max(maximum,value)
                        achieved=sum(utility[model.trace(tree,r)[1]] for r in sample)
                        assert abs(maximum-achieved)<1e-7
                        checks+=1
print(f'{checks} trained trees verified against exhaustive alternatives')
