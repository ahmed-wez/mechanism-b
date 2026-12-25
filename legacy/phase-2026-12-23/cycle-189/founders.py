"""Train founder choices only from technical experiments and calibration of the physical copier."""
from landscape import np,score,Path,json
from selection import outputs
from train import fit_counts

def trials(rng,n,count):
    d=rng.integers(2,size=(count,n));u=d^(rng.integers(8,size=d.shape)==0);v=d^(rng.integers(4,size=d.shape)==0)
    x=(2*u+v)@(4**np.arange(n-1,-1,-1))
    r=(rng.integers(4,size=count)==0).astype(int);act=rng.integers(2,size=count)
    desired=np.where(r,v.sum(axis=1)%2,d.sum(axis=1)%2);paid=act==desired
    revealed=act^(1-paid.astype(int))
    return np.bincount(4*x+2*r+revealed,minlength=4**(n+1)).reshape(-1,2,2)

def main():
    idx=np.arange(4096);st={n:outputs(n)[0] for n in range(1,5)}
    exact=sum((3*score(n,8)[0].ravel()+score(n,0)[0].ravel())*64**(4-n) for n in range(1,5))
    output={}
    for count in [2048,32768]:
        summary={}
        for seed in range(32):
            rng=np.random.default_rng(189000+seed)
            evidence=sum(fit_counts(st[n],trials(rng,n,count//4)).ravel() for n in range(1,5))
            # A standard is a written word that can be read back independently.
            # Compare circular bursts and isolated uniformly random flips as candidate copier laws.
            witnesses=[(1<<int(rng.integers(12))) for _ in range(16)]
            assert all(d.bit_count()==1 for d in witnesses)
            for mode in ['naive','error_aware','two_bytes','repair']:
                masks=[1<<k for k in range(12)]
                mutated=sum(evidence[idx^m] for m in masks)
                if mode=='naive':vals=evidence
                elif mode=='error_aware':vals=mutated
                elif mode=='two_bytes':vals=mutated+4*evidence
                else:vals=15*evidence+np.maximum.reduce([evidence[idx^m] for m in masks])
                chosen=int(np.argmax(vals))
                if mode not in summary:summary[mode]=dict(chose_faithful=0,chose_rival=0,histogram={})
                row=summary[mode];row['chose_faithful']+=int(chosen==972);row['chose_rival']+=int(chosen==1452)
                row['histogram'][chosen]=row['histogram'].get(chosen,0)+1
                if mode=='error_aware' and seed==0 and count==32768:
                    post=chosen^witnesses[0]
                    Path('constructed-child.bin').write_bytes(bytes([post//16,post%16,0]))
                    checkpoint=[chosen,witnesses[0],post]
        output[count]=summary
        print(count,{k:(v['chose_faithful'],v['chose_rival']) for k,v in summary.items()})
    output['checkpoint']=checkpoint
    Path('founders.json').write_text(json.dumps(output,indent=2)+'\n')
if __name__=='__main__':main()
