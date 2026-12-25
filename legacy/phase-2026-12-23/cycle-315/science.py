"""Test scientific inheritance on a new investigation with persistent, hidden physical regime."""
from shared import *
from succession import pairs
def phase_laws():
    weights=np.array([.5,.26,.16,.08])
    out=[]
    for terms in ([170,204,136,240],[240,160,192,204],[240,160,192,128]):
        p=np.zeros(256)
        for i,a in enumerate(terms):
            for j,b in enumerate(terms):
                if i==j:continue
                mass=weights[i]*weights[j]/(1-weights[i])
                for v,pr in ((a,.72),(a^b,.28)):
                    p[v]+=mass*pr/2;p[v^255]+=mass*pr/2
        out.append(p[Z]+p[255-Z])
    assert np.allclose(out[2],physical)
    return np.array(out)
laws=phase_laws()
def observations(family):
    return np.array([family[:,(B[Z,k]^B[Z,l])==1].sum(1) for k,l in pairs])
obs=observations(models);real=observations(laws)
def entropy(p):
    return -(p*np.log2(np.maximum(p,1e-300))).sum(axis=-1)
def update(prior,prob,y):
    joint=prior*(prob if y else 1-prob)
    return joint.sum(-1),joint/joint.sum(-1,keepdims=True)
@lru_cache(None)
def investigation(weights, distinct=False):
    chan=np.array(weights).reshape(2,2).mean(0)
    def initial(prob):
        l=(1-prob)*chan[0]+prob*chan[1]
        return l/l.sum(),l.sum()/(3*512)
    prior,pf=initial(obs[pairs.index((0,3))]);actual,ph=initial(real[pairs.index((0,3))])
    gains=entropy(prior)-sum(update(prior,obs,y)[0]*entropy(update(prior,obs,y)[1]) for y in (0,1))
    if distinct:gains[pairs.index((0,3))]=-np.inf
    j=int(np.argmax(np.round(gains,12)))
    before=-actual@np.log2(prior);after=0
    for y in (0,1):
        _,pred=update(prior,obs[j],y)
        mass=actual*(real[j] if y else 1-real[j])
        after-=mass@np.log2(pred)
    return pf,ph,float(entropy(prior)-gains[j]),float(after),float(before),pairs[j]
def main():
    rows=json.loads((D/'results.json').read_text());out=[]
    for row in rows:
        code=row['code'];fit=held=before=0;sites=set()
        for weights in noise[code].T:
            pf,ph,f,h,b,site=investigation(tuple(weights))
            fit+=pf*f;held+=ph*h;before+=ph*b;sites.add(site)
        out.append(dict(code=code,fit=fit,held=held,before=before,assays=sorted(sites)))
    (D/'science.json').write_text(json.dumps(out)+'\n')
    for i in (max(range(len(rows)),key=lambda i:rows[i]['direct']),min(range(len(rows)),key=lambda i:out[i]['fit']),min(range(len(rows)),key=lambda i:out[i]['held'])):
        print(out[i],rows[i]['fidelity'],rows[i]['direct'])
if __name__=='__main__':main()
