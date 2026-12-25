"""Match the query against sampling-frame inference and full-polytope certification."""
from objectives import HERE,json,np,Agent,torch,correct,receipts,update,sample,objective_update,measurements,K,extremes
from scipy.optimize import linprog

def audit(row):
    seed=row['seed'];rng=np.random.default_rng(seed+800)
    lo,hi=np.array(row['weights']);uniform=np.ones(K)/K
    root=Agent();root.clockless=True
    root.load_state_dict(torch.load(HERE.parent/'cycle-114/clockless_private_child.pt',weights_only=True))
    data=sample(seed,256,True);old=correct(root,data,receipts(root,data,False)[0],seed+2)
    hist=[root,old,update(old,0,seed+10),update(old,1,seed+10)]
    archive=measurements(hist,seed+100,4096)[0]
    eq=np.vstack((np.ones(K),archive[1:]-archive[0]));rhs=eq@uniform
    nets=hist+[objective_update(old,z,seed+500) for z in (lo,hi,uniform)]+[objective_update(old,z,seed+300) for z in np.eye(K)]
    h,p,*_=measurements(nets,seed+950,8192)
    fresh,fp,*_=measurements(nets,seed+999,16384)
    out=[]
    for world,z in enumerate((lo,hi)):
        groups=np.random.default_rng(seed+800).choice(K,512,p=z)
        def infer(n):return int(np.sum(np.log(hi[groups[:n]]/lo[groups[:n]]))>0)
        # A commission evaluates the SAME public cohort, applies its own charter
        # internally and releases only a rounded difference. Sampling frame can't leak it.
        ub=[];limit=[];queries=[]
        def region(delta):
            opt=linprog(-delta,A_eq=eq,b_eq=rhs,A_ub=np.array(ub) if ub else None,b_ub=limit or None,bounds=(0,1),method='highs')
            assert opt.success
            return -opt.fun
        for step in range(len(nets)*2):
            d=h[:,None,:]-h[None,:,:]
            regret=np.array([[region(d[i,j])+p[i]-p[j] for j in range(len(nets))] for i in range(len(nets))])
            candidate=regret.max(1).argmin()
            bound=regret[candidate].max()
            if bound<.0021:break
            rival=regret[candidate].argmax()
            delta=d[candidate,rival]
            answer=np.round((delta@z)/.002)*.002
            ub.extend([delta,-delta]);limit.extend([answer+.001+1e-10,-answer+.001+1e-10]);queries.append([int(candidate),int(rival)])
        actual=h@z+p
        assert actual[candidate]-actual.min()<=bound+1e-7
        test=fresh@z+fp
        out.append(dict(world=world,frame_decisions=[infer(n) for n in (1,8,32,512)],
          queries=queries,chosen=int(candidate),regret_bound=float(bound),actual_regret=float(actual[candidate]-actual.min()),
          fresh_regret=float(test[candidate]-test.min()),private_excess=float(test[fp.argmin()]-test.min())))
    return out
if __name__=='__main__':
    out=[audit(r) for r in json.loads((HERE/'results.json').read_text())]
    (HERE/'audit.json').write_text(json.dumps(out,indent=2)+'\n')
    for row in out:print([(r['frame_decisions'],len(r['queries']),r['regret_bound'],r['fresh_regret'],r['private_excess']) for r in row])
