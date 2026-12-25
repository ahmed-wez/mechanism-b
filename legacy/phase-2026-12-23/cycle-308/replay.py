"""Compile a successor for the fitted channel; score executed actions on separate physical laws."""
from itertools import product
from joint import *
from adaptive import vertices,batch
def messages(trees):
    all_bits=[]
    for k,left,right in trees:
        branches=[(truth>>B[:,site])&1 for site,truth in (left,right)]
        all_bits.append(np.where(B[:,k],branches[1],branches[0]))
    return np.array(all_bits)
def measurements(mu,trees):
    message=messages(trees)
    return np.array([[mu[:,message[m]==g].sum(axis=1) for m in range(4)] for g in range(2)])
def build(mu,trees,mode):
    ms=measurements(mu,trees)
    policy={}
    for g in range(2):
        for j in range(2):
            worlds=ms[g]@mu
            best=None
            for probe in range(9):
                total=np.zeros(3,dtype=np.int64);branch=[]
                for y in range(2):
                    sel=(np.broadcast_to(B[:,probe]==y,(4,256)) if probe<8 else np.broadcast_to((masks[:,j]==y)[:,None],(4,256)))
                    weights=worlds*sel
                    pos=weights.sum(axis=0)@B
                    forecast=2*pos>weights.sum()
                    flip=mode=='private' and weights[masks[:,j]==1].sum()>weights[masks[:,j]==0].sum()
                    science=weights.sum(axis=0)@(B==forecast).sum(axis=1)
                    total+=[science+weights[masks[:,j]==flip].sum(),(1-int(flip))*weights.sum(),science]
                    branch.append([forecast.astype(int).tolist(),int(flip)])
                key=tuple(total)
                if best is None or key>best[0]:best=(key,[probe,branch])
            policy[str((g,j))]=best[1]
    return policy
def run(mu,nu,trees,packet):
    prior=measurements(mu,trees);prior=prior/mu.sum(axis=1)
    joint=prior@(nu/nu.sum(axis=1)[:,None])/16
    statistics=np.zeros(4)
    for (g,j,m) in product(range(2),range(2),range(4)):
        probe,branches=packet[str((g,j))]
        for y,(prediction,flip) in enumerate(branches):
            observed=B[:,probe] if probe<8 else np.full(256,masks[m,j])
            weights=joint[g,m]*(observed==y)
            hits=(B==prediction).sum(axis=1)
            statistics += [weights@(hits+int(flip==masks[m,j])),weights.sum()*(1-flip),weights@hits,weights.sum()*int(probe==8)]
    return statistics.tolist()
def main():
    output=[];source=json.loads((HERE/'adaptive.json').read_text()); laws=np.array([physical(i) for i in range(3)])
    for r in source:
        mu=training(r['n']); trees=r['trees'];ch=build(mu,trees,r['who'])
        file=HERE/f"child-{r['n']}-{r['who']}.json"
        file.write_text(json.dumps(ch)+'\n');ch=json.loads(file.read_text())
        base=run(mu,mu,trees,ch)
        np.testing.assert_allclose(base[:3],np.array(r['key'])/r['den'],atol=1e-11,rtol=0)
        points,_=vertices(mu)
        q=np.concatenate([np.repeat(points[:,None,:],4,axis=1),
                 np.array([np.tile(np.array(bits)[:,None],(1,2))*mu[0].sum() for bits in product((0,1),repeat=4)])])
        separate=batch(q,mu,'private')[0].max()/r['den']
        obs=dict(n=r['n'],who=r['who'],fit=base,separate=separate,stable=run(laws[:2],laws[:2],trees,ch),
                 shifted=run(laws[:2],laws[[0,2]],trees,ch))
        output.append(obs);print(obs)
    (HERE/'replay.json').write_text(json.dumps(output,indent=2)+'\n')
if __name__=='__main__':main()
