"""Independent integer recursion: maximum hits, then fewest total reads at each loss count."""
from prototype import types,targets,ops,prior,F,cache,json
def frontier(rectified,no_descendant_on_loss=False):
    predictions=[[((w[i]+a*w[j])>0)-((w[i]+a*w[j])<0) for i,j,a in targets] for w in types]
    @cache
    def guess(ids):
        return sum(max(sum(predictions[i][t]==v for i in ids) for v in (-1,0,1)) for t in range(len(targets)))
    @cache
    def table(ids,depth):
        out={0:(guess(ids),0)}
        if not depth:return out
        for port,sign,divisor in ops:
            branch={}
            for i in ids:
                force=types[i][port]*sign/divisor
                obs=None if force>2 else int(max(force,0.) if rectified else force)
                branch.setdefault(obs,[]).append(i)
            joint={0:(0,-len(ids))}
            for obs,group in branch.items():
                sub={len(group):(0 if no_descendant_on_loss else guess(tuple(group)),0)} if obs is None else table(tuple(group),depth-1)
                updated={}
                for k,(x,y) in joint.items():
                    for n,(z,c) in sub.items():
                        count=k+n;v=x+z,y+c
                        updated[count]=max(updated.get(count,(-1,0)),v)
                joint=updated
            for count,v in joint.items():out[count]=max(out.get(count,(-1,0)),v)
        return out
    return table
if __name__=='__main__':
    out={}
    for r in (False,True):
        compute=frontier(r)
        for d in (1,2,3,4):
            tab=compute(prior,d);hi=max(v[0] for v in tab.values())
            risk=[k for k,v in tab.items() if v[0]==hi]
            efficient=max(tab[k][1] for k in risk)
            cheap=[k for k in risk if tab[k][1]==efficient]
            toll=min(F(tab[0][0]-v[0],12*k) for k,v in tab.items() if k)
            out[str((r,d))]=dict(max_hits=hi,accuracy_optimal_lost_counts=risk,least_reads_lost_counts=cheap,
                                 indifference_salvage=str(toll),frontier=tab)
    print(json.dumps(out))
