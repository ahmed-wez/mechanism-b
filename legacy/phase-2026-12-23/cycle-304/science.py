"""Exact comparisons of observation channels created by service decisions."""
from pathlib import Path
import json,sys,itertools
import numpy as np
import networkx as nx
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'cycle-301'))
from tails import beneficiary,panels,exact_physical_weights
A=np.arange(128)
def masses(rule,law):
    hist=np.zeros(128,np.int64)
    for act,ids in zip(rule,panels):
        np.add.at(hist,127 ^ beneficiary[ids] ^ act,law[ids])
    return hist
def comparison(first,second):
    # Largest upward-set probability gap in favor of second, via maximum closure.
    delta=second-first
    g=nx.DiGraph();g.add_nodes_from(['s','t',*range(128)])
    pos=int(delta[delta>0].sum())
    for s,n in enumerate(delta):
        if n>0:g.add_edge('s',s,capacity=int(n))
        if n<0:g.add_edge(s,'t',capacity=-int(n))
        for i in range(7):
            if not s>>i&1:g.add_edge(s,s|(1<<i),capacity=1+pos)
    cut,part=nx.minimum_cut(g,'s','t')
    up=sorted(set(range(128))&part[0])
    minima=[s for s in up if not any((t&s)==t and t!=s for t in up)]
    assert all(any((s&t)==t for t in minima)==(s in up) for s in range(128))
    gap=int(delta[up].sum())
    assert gap==pos-cut
    return dict(gap=gap,den=int(first.sum()),minima=minima)
def optimal(law):
    # A next investigation needs all bits in a specified pair or singleton.
    required=[1<<i for i in range(7)]+[(1<<i)|(1<<j) for i,j in itertools.combinations(range(7),2)]
    wrong=0;ex=None;regrets=[]
    for n,ids in enumerate(panels):
        masks=127 ^ A[:,None] ^ beneficiary[ids]
        v=np.array([((masks&r)==r) @ law[ids] for r in required])
        ok=v==v.max(axis=1)[:,None]
        assert ok[:7].all(axis=0).any()
        if not ok.all(axis=0).any():
            wrong+=1
            if ex is None:
                # Find one pair in conflict with maximizing all singleton probabilities.
                for j in range(7,len(required)):
                    if not (ok[j]&ok[:7].all(axis=0)).any():
                        ex=dict(panel=n,pair=required[j]);break
        best_single=ok[:7].all(axis=0)
        regrets.append((v.max(axis=1)-v[:,best_single].max(axis=1)).tolist())
    total=np.sum(regrets,axis=0)
    return dict(incompatible=wrong,example=ex,largest_pair_regret=int(max(total)),worst_required=required[int(total.argmax())],den=int(56*sum(law)))
def main():
    records=[r for r in json.loads((HERE.parent/'cycle-296/results.json').read_text()) if r['paid']==0]
    tables=json.loads((HERE.parent/'cycle-303/results.json').read_text())
    out=[]
    for r,t in zip(records,tables):
        row={}
        for name,law in [('fit',np.array(r['model'])),('target',exact_physical_weights())]:
            h=masses(t['tables']['beneficiary'],law);p=masses(t['tables']['private'],law)
            row[name]=dict(h_witness=comparison(p,h),p_witness=comparison(h,p),optimal=optimal(law))
        out.append(row);print(r['n'],[(k,[(round(a['gap']/a['den'],4),len(a['minima'])) for a in (v['h_witness'],v['p_witness'])],v['optimal']) for k,v in row.items()])
    (HERE/'results.json').write_text(json.dumps(out,indent=2)+'\n')
if __name__=='__main__':main()
