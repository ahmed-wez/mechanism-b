"""Replay the second investigation independently and audit the equal-client condition."""
from future_readings import *
def audit(row):
    model=row['model'];held=exact_physical_weights().tolist()
    routes=row['research'];paid=row['paid']
    @lru_cache(None)
    def forecast(mask,obs):
        ws=[w for w in range(256) if w&mask==obs];n=sum(model[w] for w in ws)
        return sum(1<<i for i in range(8) if 2*sum(model[w] for w in ws if w>>i&1)>n)
    for start in range(256):
        a=b=0
        for w in range(256):
            m=start
            for _ in range(paid):
                i=routes[f'{m},{w&m}']
                if i<0:break
                assert not m>>i&1
                m|=1<<i
            net=20*(8-(forecast(m,w&m)^w).bit_count())-3*(m.bit_count()-start.bit_count())
            a+=model[w]*net;b+=held[w]*net
        assert (a,b)==(row['future_fit'][start],row['future_target'][start])
    V=row['future_fit'];z=20*sum(model)
    assert all(V[s|1<<i]>=V[s] for s in range(256) for i in range(8))
    by_size=[[V[m]/z for m in range(256) if m.bit_count()==k] for k in range(9)]
    return dict(n=row['n'],paid=paid,
                same_size_range=max(max(values)-min(values) for values in by_size),
                anonymous_marginals=np.diff([np.mean(vals) for vals in by_size]).tolist(),
                target_without_clients=row['future_target'][0]/(20*sum(held)))
if __name__=='__main__':
    reset=np.ones(256,dtype=int);v,_,_=future(reset,reset,8)
    assert all(value==256*(160-3*(8-i.bit_count())) for i,value in enumerate(v))
    rows=[audit(r) for r in json.loads((HERE/'results.json').read_text())]
    (HERE/'audit.json').write_text(json.dumps(rows,indent=2)+'\n')
    for r in rows:print(r['n'],r['paid'],round(r['same_size_range'],3),round(r['target_without_clients'],3))
