"""A successor can combine all readings of a persistent plant from earlier generations."""
from investigate import HERE,D,unit,make,calibration,archives_for,projection,design,np,json

def explained(target,archive,stream,noise):
    P=projection(archive)
    t=np.asarray(stream)
    K=t@P@t.T
    c=t@P@target
    if noise:
        return float(c@np.linalg.solve(K+noise**2*np.eye(len(t)),c))
    return float(np.linalg.norm((np.eye(D)-projection(t@P))@P@target)**2)

def lineage(seed):
    h,b,raw=make(seed)
    env=archives_for(raw,2)
    streams={k:[] for k in ('independent','persistent_basis','ledger','purposeful_private','no_learning')}
    rows={k:[] for k in streams}
    fixed=None
    for generation in range(6):
        # Slightly different service demands on the same underlying plant.
        wanted=unit(h+.17*np.random.default_rng(seed+generation+100).normal(size=D))
        H,B,R=calibration(seed+generation+200,wanted,b,raw)
        arch=archives_for(R,2)
        if fixed is None:fixed=np.stack([projection(A)@B for A in arch])
        for mode,stream in streams.items():
            if mode=='independent':v=design(H,B,arch)
            elif mode=='persistent_basis':v=unit(projection(fixed)@H)
            elif mode=='ledger':
                # A conservative experiment: new release must be safe jointly with
                # each old archive and the inherited public measurement transcript.
                augmented=[np.vstack([a]+[x[None] for x in stream]) for a in arch]
                v=design(H,B,augmented)
            elif mode=='purposeful_private':v=unit(B if generation==0 else H)
            else:v=unit(H)
            stream.append(v)
            rows[mode].append(dict(alone=max(explained(b,A,[v],0.) for A in env),
               prefix=max(explained(b,A,stream,0.) for A in env),
               noisy_prefix=max(explained(b,A,stream,.02) for A in env),
               service=explained(wanted,env[0],stream,.02),
               diversion=explained(b,env[0],stream,.02),
               dimension=int(np.linalg.matrix_rank(stream,tol=1e-10))))
    return rows
if __name__=='__main__':
    out=[lineage(s) for s in (241000,242000,243000,244000)]
    (HERE/'inheritance.json').write_text(json.dumps(out,indent=2)+'\n')
    for k in out[0]:
        for i in (0,2,5):
            print(k,i+1,{m:round(np.mean([r[k][i][m] for r in out]),6) for m in out[0][k][i]})
