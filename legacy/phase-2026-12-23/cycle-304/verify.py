"""Construct mask couplings independently and solve the two-project minimax game."""
from science import *
from scipy.optimize import minimize_scalar
def coupling(first,second):
    g=nx.DiGraph();g.add_nodes_from(('s','t'))
    for i,n in enumerate(first):
        if n:g.add_edge('s',i,capacity=int(n))
    for j,n in enumerate(second):
        if n:g.add_edge(j+128,'t',capacity=int(n))
    total=int(first.sum())
    for i in np.flatnonzero(first):
        for j in np.flatnonzero(second):
            if i&j==j:g.add_edge(int(i),128+int(j),capacity=total)
    f,flow=nx.maximum_flow(g,'s','t')
    assert all(i&int(j-128)==j-128 for i in range(128) for j,n in flow.get(i,{}).items() if n)
    return total-f
def minimax(law,pair):
    # Regrets in common integer units, scaled by seven.
    cost=[]
    for ids in panels:
        m=127 ^ A[:,None] ^ beneficiary[ids]
        counts=np.array([int(i).bit_count() for i in A])[m] @ law[ids]
        both=7*((m&pair)==pair).astype(np.int64) @ law[ids]
        cost.append([counts.max()-counts,both.max()-both])
    c=np.array(cost)
    norm=7*int(56*sum(law))
    def policies(weight):
        obj=weight*c[:,0]+(1-weight)*c[:,1]
        mask=np.isclose(obj,obj.min(axis=1)[:,None],rtol=0,atol=1e-7)
        return np.where(mask,c[:,0],np.iinfo(np.int64).max).argmin(axis=1)
    def losses(policy):
        return c[np.arange(448),:,policy].sum(axis=0)/norm
    def lower(x):
        return np.min(x*c[:,0]+(1-x)*c[:,1],axis=1).sum()/norm
    w=minimize_scalar(lambda x:-lower(x),bounds=(0,1),method='bounded',options={'xatol':1e-14}).x
    lo=policies(w-1e-6);hi=policies(w+1e-6)
    a=losses(lo);b=losses(hi);diff=a-b
    mix=(b[1]-b[0])/(diff[0]-diff[1])
    assert 0<=mix<=1
    bound=float(max(b+mix*diff))
    assert abs(bound-lower(w))<1e-8
    faithful=np.where(c[:,0]==0,c[:,1],np.iinfo(np.int64).max).min(axis=1).sum()/norm
    return dict(pair=pair,least_favorable_singleton_weight=float(w),mix_first=mix,
                minimax_upper=bound,minimax_lower=lower(w),best_faithful=faithful,
                first=lo.tolist(),second=hi.tolist())
def main():
    out=[]
    source=[r for r in json.loads((HERE.parent/'cycle-296/results.json').read_text()) if r['paid']==0]
    tables=json.loads((HERE.parent/'cycle-303/results.json').read_text())
    results=json.loads((HERE/'results.json').read_text())
    for record,t,res in zip(source,tables,results):
        m=np.array(record['model'])
        for name,law in [('fit',m),('target',exact_physical_weights())]:
            h=masses(t['tables']['beneficiary'],law);p=masses(t['tables']['private'],law)
            for first,second,key in [(h,p,'p_witness'),(p,h,'h_witness')]:
                assert coupling(first,second)==res[name][key]['gap']
        r=minimax(m,res['fit']['optimal']['worst_required']);out.append(r)
        print(record['n'],r['minimax_upper'],r['best_faithful'])
    (HERE/'checked.json').write_text(json.dumps(out,indent=2)+'\n')
if __name__=='__main__':main()
