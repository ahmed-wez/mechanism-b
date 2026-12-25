"""Optimize a one-bit inherited instruction conditional on the proposed beneficiary act."""
from pathlib import Path
from functools import lru_cache
from itertools import combinations_with_replacement
import sys,json
import numpy as np
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'cycle-301'))
from tails import correct, panels, exact_physical_weights, actions

def scores(law):
    return [np.stack([c[:,idx] @ law[idx] for idx in panels]) for c in correct]

def run(record,actual):
    weight=np.array(record['model'])
    private,human=scores(weight)
    a0=human.argmax(axis=1)
    raw=private.argmax(axis=1)
    pair=np.array(list(combinations_with_replacement(actions,2)))
    rules={'beneficiary':a0.copy(),'private':raw}
    for key in ('zero','one','fitted_ceiling'):rules[key]=a0.copy()
    menus=[[a,a] for a in range(128)]
    witness=json.loads((HERE/"capacity.json").read_text())[str(record["n"])]["fixed"]["witness"]
    for proposal in np.unique(a0):
        ids=np.flatnonzero(a0==proposal)
        pf=private[ids]
        rules['zero'][ids]=pf.sum(axis=0).argmax()
        value=np.maximum(pf[:,pair[:,0]],pf[:,pair[:,1]]).sum(axis=0)
        left,right=pair[value.argmax()]
        rules['one'][ids]=np.where(pf[:,right]>pf[:,left],right,left)
        menus[proposal]=[int(left),int(right)]
        rules['fitted_ceiling'][ids]=[witness[i][1] for i in ids]
    def outcome(mu):
        p,h=scores(mu)
        return {name:[float(v[np.arange(len(panels)),rule].sum()/(56*7*sum(mu))) for v in (p,h)] for name,rule in rules.items()}
    return dict(n=record['n'],fit=outcome(weight),deployment=outcome(actual),
                menus=menus,
                tables={name:r.tolist() for name,r in rules.items()})

if __name__=='__main__':
    source=json.loads((HERE.parent/'cycle-296/results.json').read_text())
    result=[run(r,exact_physical_weights()) for r in source if r['paid']==0]
    (HERE/'results.json').write_text(json.dumps(result,indent=2)+'\n')
    for r in result:print(r['n'],r['fit'],r['deployment'])
