"""Exact finite-horizon scientist: learn as a by-product of correct service."""
from investigator import prepare
from identification import masks,keys,axes,lost,Path,json,product,F
import numpy as np
def main():
    hist,events,c,d=prepare()
    ma=np.repeat(np.arange(256),256);mb=np.tile(np.arange(256),256)
    # If a bit is missing, the peer must see it AND the relative offset at
    # that coordinate must be known. There is at most one possible hidden
    # flip on any common coordinate for this pair of sites.
    impossible=np.zeros(len(ma),bool);required=np.zeros(len(ma),int)
    for t,u in product(range(8),repeat=2):
        a=ma>>t&1;b=mb>>u&1
        if axes[t]==axes[u]:impossible|=(a&b).astype(bool)
        for site,i in enumerate((t,u)):
            if i not in lost[site]:continue
            unseen=(a if axes[t]==axes[i] else 0)|(b if axes[u]==axes[i] else 0)
            required|=unseen<<keys.index((site,i))
    feasible=[];fixed=[]
    for s in range(64):
        idx=np.flatnonzero(~impossible & ((required & ~s)==0))
        # Same distribution of acquired facts means same continuation; keep
        # the cheapest such action, breaking current work ties by damage.
        order=idx[np.lexsort((idx,d[idx],c[idx]))]
        _,sel=np.unique(hist[order],axis=0,return_index=True)
        feasible.append(order[sel]);fixed.append(int(c[order[0]]))
    V=np.zeros(64);L=np.zeros(64);results={};actions=[]
    for steps in range(1,41):
        nv=np.zeros(64);nl=np.zeros(64);acts=[]
        for s,idx in enumerate(feasible):
            v=(c[idx]+hist[idx]@V[s|events])/64
            losses=(d[idx]+hist[idx]@L[s|events])/64
            # Work determines the choice; losses break numerical ties only.
            subset=np.flatnonzero(v<=v.min()+1e-11);i=subset[losses[subset].argmin()]
            nv[s]=v[i];nl[s]=losses[i];acts.append(int(idx[i]))
        V,L=nv,nl;actions.append(acts)
        if steps in (1,2,8,32,40):
            results[steps]=dict(work=V[0],damage=L[0],first=divmod(acts[0],256),
                frozen=steps*fixed[0]/64,full_info=steps*fixed[63]/64)
    # Bound the true all-action optimum with integer downward-rounded values.
    # Upper bound independently evaluates the selected policy with upward rounding.
    scale=100000;lo=np.zeros(64,np.int64);hi=lo.copy()
    for acts in actions:
        low=[];high=[]
        for s,(idx,a) in enumerate(zip(feasible,acts)):
            low.append(((c[idx]*scale+hist[idx]@lo[s|events])//64).min())
            high.append((c[a]*scale+hist[a]@hi[s|events]+63)//64)
        lo=np.array(low);hi=np.array(high)
    out=dict(values=results,forty_bounds=[str(F(int(lo[0]),scale)),str(F(int(hi[0]),scale))],policy=actions)
    print(results,out['forty_bounds']);Path('service.json').write_text(json.dumps(out)+'\n')
if __name__=='__main__':main()
