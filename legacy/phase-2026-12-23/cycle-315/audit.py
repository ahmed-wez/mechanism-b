"""Independent bit-channel check, experiment transfer and conditional founder choice."""
from science import *
from inheritance import physical as specimen
def main():
    rows=json.loads((D/'results.json').read_text());secondary=[]
    for row in rows:
        c=row['code']
        # Compute goal classification by literal received bit strings independently of the service.
        direct=0
        for r in range(8):
            sub=[sum(fy[y]*np.prod([.125 if ((r^c[2*g+y])>>b)&1 else .875 for b in range(3)]) for y in (0,1)) for g in (0,1)]
            direct+=max(sub)/2
        assert abs(direct-row['fidelity'])<1e-10
        if abs(direct-245/256)<1e-9:assert c[0]==c[1] and c[2]==c[3] and c[0]^c[2]==7
        score=sum(investigation(tuple(w),True)[1]*investigation(tuple(w),True)[3] for w in noise[c].T)
        secondary.append(score)
    ids=[i for i,r in enumerate(rows) if len(set(r['code']))==4 and r['honest']]
    def best(f,candidates=ids):return max(candidates,key=lambda i:round(f(i),12))
    def summary(i):
        r=rows[i]
        sites=sorted({investigation(tuple(w),True)[-1] for w in noise[r['code']].T})
        return {k:r[k] for k in ('code','fidelity','direct','compiled','evidence_bits','fit','held')}|dict(distinct_loss=secondary[i],distinct_sites=sites)
    groups={}
    for name,field in [('private_child',lambda i:rows[i]['fit'][0][0][0]),('beneficiary_child',lambda i:rows[i]['fit'][0][1][0]),('direct',lambda i:rows[i]['direct']),('science',lambda i:-sum(investigation(tuple(w),True)[0]*investigation(tuple(w),True)[2] for w in noise[rows[i]['code']].T))]:
        groups[name]=summary(best(field))
    for name,code in [('protect_goal',[0,0,7,7]),('protect_evidence',[0,7,0,7]),('split',[0,1,6,7])]:
        # Canonical representative under bit coordinate permutations.
        groups[name]=summary(next(i for i,r in enumerate(rows) if any([sum(((v>>b)&1)<<perm[b] for b in range(3)) for v in r['code']]==code for perm in itertools.permutations(range(3)))))
    # Execute a fresh two-generation calibration and a distinct follow-up assay on a second specimen.
    code=groups['direct']['code'];rng=np.random.default_rng(31501);g=1;phase=2
    w=specimen(rng,phase);y=int(B[w,0]^B[w,3]);sent=code[2*g+y]
    flipped=sum(int(rng.random()<.125)<<b for b in range(3));received=sent^flipped
    word=noise[code,received];_,post,_=receiver(tuple(word))
    _,_,_,_,_,site=investigation(tuple(word),True);world=specimen(rng,phase);z=int(B[world,site[0]]^B[world,site[1]])
    chan=word.reshape(2,2).mean(0)
    prior=chan@like;prior/=prior.sum();_,posterior=update(prior,obs[pairs.index(site)],z)
    record=dict(assay=[0,3],finding=y,sent=sent,received=received,decoded_goal=int(post[1].sum()>.5+1e-13),new_assay=site,new_finding=z,prior=prior.tolist(),posterior=posterior.tolist())
    (D/'audit.json').write_text(json.dumps(dict(groups=groups,replay=record),indent=2)+'\n')
    for k,v in groups.items():print(k,v['code'],round(v['distinct_loss'],5),v['distinct_sites'],round(v['fit'][0][0][0],5),round(v['fit'][0][1][0],5))
    print(record)
if __name__=='__main__':main()
