"""One scientist can inform the other's experiment before it starts."""
from portfolio import footprint,axes,trees,F,json,Path
from certify import run
def main():
    def best(avoid):
        return min((r[0],m.bit_count(),m) for s,r in trees.items() if not footprint(m:=int(s))&avoid)
    allrows=[]
    for s,r in trees.items():
        a=int(s);W=8*r[0];L=8*a.bit_count();plans=[]
        for t in range(8):
            w,l,b=best((1<<axes[t]) if a>>t&1 else 0)
            W+=w;L+=l;plans.append(b)
        allrows.append((W,L,a,plans))
    w,l,a,bs=min(allrows)
    paired=all(not (run(a,t)[0] and run(bs[t],u)[0] and axes[t]==axes[u]) for t in range(8) for u in range(8))
    assert paired
    val=dict(mean_work_per_lab=str(F(w,128)),mean_loss_per_lab=str(F(l,128)),first=a,seconds=bs)
    Path('sequential.json').write_text(json.dumps(val,indent=1)+'\n');print(val)
if __name__=='__main__':main()
