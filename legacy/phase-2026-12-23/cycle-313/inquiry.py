"""Choose a parity experiment that improves the next distinct specimen's service."""
from quotient import *
def main():
    base=json.loads((D.parent/'cycle-288/results.json').read_text())['stages'][-1]['log']
    recent=json.loads((D.parent/'cycle-312/results.json').read_text())['new_records']
    regimes=np.array([learn(packet(batch)) for batch in (base[:36],base[36:],recent)])
    regimes/=regimes.sum(1,keepdims=True)
    q=regimes.mean(0)
    wt=np.array(exact_physical_weights(),float);law=wt/wt.sum()
    out=[]
    for t in ('P','H'):
        before,_,original=compile_actions(q,t,2)
        values=[]
        for k,l in pairs:
            b=B[Z,k]^B[Z,l];a=B[:,k]^B[:,l]
            expect=0;held=0;sites=[];probs=[]
            for y in (0,1):
                likelihood=regimes[:,b==y].sum(1)
                mass=float(likelihood.mean())
                posterior=likelihood/likelihood.sum()
                v,s,acts=compile_actions(posterior@regimes,t,2)
                expect+=mass*v/7;held+=law[a==y].sum()*rate(law,acts,t)
                probs.append(posterior.tolist());sites.append(s)
            values.append(dict(pair=(k,l),fit=expect,held=held,sites=sites,posterior=probs))
        best=max(values,key=lambda v:round(v['fit'],12))
        # Execute the selected test on a fresh specimen; hidden state used only by simulator.
        rng=np.random.default_rng(31301)
        from inheritance import physical
        w=physical(rng,2);k,l=best['pair'];parity=int(B[w,k]^B[w,l])
        out.append(dict(target=t,best=best,fit_no=before/7,held_no=rate(law,original,t),
                        fit_random=float(np.mean([v['fit'] for v in values])),
                        held_random=float(np.mean([v['held'] for v in values])),
                        fresh_observation=parity,issued_sites=best['sites'][parity],all_pairs=values))
    (D/'inquiry.json').write_text(json.dumps(out,indent=2)+'\n')
    for r in out:print({k:v for k,v in r.items() if k!='all_pairs'})
if __name__=='__main__':main()
