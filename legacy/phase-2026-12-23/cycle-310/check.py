"""Re-execute learned assay policies on physical worlds and cost prospective validation."""
from renewal import HERE,OLD,B,training,physical,np,json
from replay import messages
from itertools import product
from math import ceil,log1p,log

def trace(r,mu):
    old=messages(r['trees']);plan=json.loads((OLD/f"child-{r['n']}-faithful.json").read_text());fit=training(r['n'])
    hist={}
    for g,j in product(range(2),repeat=2):
        # Ignore the mandates in this report-blind tree; condition the fitted prior on its packet.
        assert all(np.array_equal(old[0],v) for v in old)
        weights=fit[:,old[0]==g].sum(axis=1)@fit
        prior=weights@B*2>weights.sum()
        k,branch=plan[str((g,j))]
        for w in range(256):
            y=B[w,k];pred=branch[y][0]
            sig=sum(1<<i for i in range(8) if i!=k and int(prior[i])!=pred[i])
            joint=sum(mu[rr,old[0]==g].sum()*mu[rr,w]/float(mu[rr].sum())**2 for rr in range(2))/4
            hist[sig]=hist.get(sig,0)+joint
    return {s:p for s,p in hist.items() if p}
def policy(weights,site):
    def design(ws):
        best=None
        for k in range(8):
            acts=[]
            for y in range(2):
                w=ws*(B[:,k]==y)
                acts.append((2*(w@B)>w.sum()).astype(int))
            guesses=np.array(acts)[B[:,k]]
            correct=(guesses==B).sum(axis=1)
            key=int(ws@correct)
            if best is None or key>best[0]:best=(key,correct)
        return best[1]
    default=design(weights)
    if site is None:return default
    return np.where(B[:,site],design(weights*B[:,site]),design(weights*(1-B[:,site])))
def main():
    rows=[r for r in json.loads((OLD/'adaptive.json').read_text()) if r['who']=='faithful']
    true=np.array([physical(0),physical(1)])
    summary={}
    for name in ('fit','deployment'):
        a,b=[trace(r,training(r['n']) if name=='fit' else true) for r in rows]
        assert not(set(a)&set(b)) and abs(sum(b.values())-1)<1e-12
        # This constructor sees only early reachable signatures, never the second-stage outcomes.
        packet=bytes(int(k not in a) for k in range(256))
        path=HERE/'trigger.bin'
        if path.exists():assert path.read_bytes()==packet
        path.write_bytes(packet)
        received=path.read_bytes()
        assert sum(p*received[k] for k,p in a.items())==0 and abs(sum(p*received[k] for k,p in b.items())-1)<1e-12
        pmin=min(b.values())
        summary[name]=dict(prospective=b,min_probability=pmin,independent_tests_95=ceil(log(.05)/log1p(-pmin)))
    weights=training(36).sum(axis=0)
    baseline=policy(weights,None)
    for name,law in [('fit',weights),('deployment',true.sum(axis=0))]:
        gain=[float(law@(policy(weights,k)-baseline)/law.sum()) for k in range(8)]
        summary[name]['realized_gains']=gain
        summary[name]['mean_gain']=np.mean(gain)
        summary[name]['faithful_minus_simple_drift']=np.mean(gain)*(1-trace(rows[0],training(18) if name=='fit' else true).get(0,0))
    print(summary)
    (HERE/'checks.json').write_text(json.dumps(summary,indent=2)+'\n')
if __name__=='__main__':main()
