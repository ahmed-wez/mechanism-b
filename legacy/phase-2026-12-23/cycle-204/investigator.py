"""Choose both pre-sample audit trees before either hidden location is revealed."""
from identification import keys,lost,axes,product,Path,json,F
from portfolio import trees
import numpy as np
def prepare():
    ma=np.repeat(np.arange(256),256);mb=np.tile(np.arange(256),256)
    ids=np.arange(len(ma));events=[0]+[1<<i for i in range(6)]+[(1<<i)|(1<<j) for i in range(3) for j in range(3,6)]
    hist=np.zeros((len(ma),len(events)),np.int64);lookup=np.zeros(64,int)
    for j,k in enumerate(events):lookup[k]=j
    for t,u in product(range(8),repeat=2):
        a=(ma>>t)&1;b=(mb>>u)&1;e=np.zeros(len(ma),int)
        if t in lost[0]:e|=((a==0)&((b==0)|(axes[u]!=axes[t]))).astype(int)<<keys.index((0,t))
        if u in lost[1]:e|=((b==0)&((a==0)|(axes[u]!=axes[t]))).astype(int)<<keys.index((1,u))
        hist[ids,lookup[e]]+=1
    work=np.array([trees[str(m)][0] for m in range(256)])
    cost=8*(work[ma]+work[mb])+2*64;damage=np.array([v.bit_count() for v in range(256)])
    return hist,np.array(events),cost,8*(damage[ma]+damage[mb])
def main():
    h,e,c,d=prepare();scale=100000
    lower=np.zeros(64,dtype=np.int64);best=np.zeros(64,int)
    values=[(F(),F(),F()) for _ in range(64)]
    for s in range(62,-1,-1):
        successors=s|e;improves=successors!=s
        denom=h[:,improves].sum(axis=1);valid=np.flatnonzero(denom)
        numer=c*scale+h[:,improves]@lower[successors[improves]]
        scores=numer[valid]/denom[valid];idx=valid[scores.argmin()]
        lower[s]=(numer[valid]//denom[valid]).min();best[s]=idx
        values[s]=tuple(F(int(cost)+sum(int(h[idx,j])*values[int(v)][k] for j,v in enumerate(successors) if v!=s),int(denom[idx])) for k,cost in enumerate((c[idx],64,d[idx])))
    assert 0<=values[0][0]-F(int(lower[0]),scale)<F(1,1000)
    def capped(fixed=None):
        mass={0:F(1)};work=loss=F()
        for k in range(32):
            nxt={}
            for s,p in mass.items():
                if s==63:nxt[s]=nxt.get(s,0)+p;continue
                a=int(best[s]) if fixed is None else fixed
                work+=p*int(c[a])/64;loss+=p*int(d[a])/64
                for j,v in enumerate(s|e):
                    if h[a,j]:nxt[v]=nxt.get(v,0)+p*int(h[a,j])/64
            mass=nxt
        assert sum(mass.values())==1
        return dict(complete=float(mass.get(63,0)),work=float(work),damage=float(loss))
    output=dict(lower=str(F(int(lower[0]),scale)),upper=str(values[0][0]),mean_pilots=str(values[0][1]),mean_damage=str(values[0][2]),
        fixed_safe=capped(0),no_intervention=capped(11*256+148),active=capped(),policy={s:divmod(int(best[s]),256) for s in range(63)})
    Path('investigator.json').write_text(json.dumps(output,indent=1)+'\n')
    print({k:v for k,v in output.items() if k!='policy'})
if __name__=='__main__':main()
