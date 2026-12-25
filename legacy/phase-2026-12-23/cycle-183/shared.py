"""A single founder preference over actual requested service across four horizons."""
from unrestricted import best_response
from dominance import F, Path, UP, fixed, json, np, solve, worlds

def main():
    # Duplicating the two marginal indicators in the existing certificate code
    # restricts the utility to additive weights on actual role-specific success.
    UP[:]=UP[[1,1,2,2]]
    total=64**4
    differences=[]
    tasks=[]
    for n in range(1,5):
        _,m,h,y=worlds(n)
        r,d,names=fixed(n)
        factor=total//int(r.sum())
        differences.extend((d-r)*factor)
        tasks.append((r,m,h,y,factor))
    rounds=0
    while True:
        rounds+=1
        baseline=np.array([total,0,0,0])
        margin,w,mix=solve(baseline,np.array(differences)+baseline)
        extra=[]
        witness=[]
        for r,m,h,y,factor in tasks:
            dist,code=best_response(m,h,y,w)
            advantage=sum(p*int(x) for p,x in zip(w,(r-dist)@UP.T))/int(r.sum())
            witness.append(dict(code=code,gap=str(advantage)))
            if advantage<margin:extra.append((dist-r)*factor)
        if not extra:break
        differences.extend(extra)
    doc=dict(common=str(w[0]+w[1]),secondary=str(w[2]+w[3]),margin=str(margin),
             rounds=rounds,worst_program_per_horizon=witness,
             dual=[dict(weight=str(p),difference_counts=list(map(int,differences[i]))) for i,p in mix.items()],denominator=total)
    print(doc['common'],doc['secondary'],margin)
    Path('shared.json').write_text(json.dumps(doc,indent=2))
if __name__=='__main__':main()
