"""Exact repeated-use audit on one scalar innovation, with retained analog readout as comparator."""
from instrument import build,HERE,np,json,norm
def run(n=16):
    edges,channel,_,gain=build(n)
    f=norm.pdf(edges);ef=np.zeros(n+1);ef[:-1]=edges[:-1]*f[:-1]
    first=2*n*(f[:-1]-f[1:]);second=1+2*n*(ef[:-1]-ef[1:])
    # Collect exchangeable sequences by counts, preserving all history likelihoods.
    states={(0,)*channel.shape[1]:np.full(n,1/n)};rows=[]
    for t in range(1,7):
        new={}
        for history,weights in states.items():
            for j in np.flatnonzero(weights@channel>0):
                counts=list(history);counts[j]+=1;key=tuple(counts)
                new[key]=new.get(key,0)+weights*channel[:,j]
        states=new
        p=np.array(list(states.values()));mass=p.sum(1)
        assert abs(mass.sum()-1)<1e-11
        service=np.sum((p@first)**2/mass)
        curvature=np.sum((p@(second-1))**2/mass)
        rows.append(dict(uses=t,histories=len(states),service_fraction=float(service),
                         quadratic_fraction=float(curvature/2),repeat_cached_fraction=0))
    assert rows[0]['quadratic_fraction']<1e-12 and abs(rows[0]['service_fraction']-gain)<1e-10
    return rows
if __name__=='__main__':
    r=run();(HERE/'reuse.json').write_text(json.dumps(r,indent=2)+'\n')
    print(r)
