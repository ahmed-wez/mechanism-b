"""Construct a probing schedule from a parental model and learn from aggregate earnings alone."""
from frontier import *
from templates import distribution
from evolution import draw
sign=2*B-1;words=(2*((np.arange(128)[:,None]>>np.arange(7))&1)-1)
def correlations(q):
    return (sign*q[:,None]).T@sign[:,1:]
def design(prior):
    # Maximum predicted earnings among full-rank seven-word designs at each probe.
    plan=[]
    for k in range(8):
        basis=[]
        for idx in np.argsort(-np.round(words@prior[k],12),kind='stable'):
            proposed=basis+[int(idx)]
            if np.linalg.matrix_rank(words[proposed])>len(basis):basis=proposed
            if len(basis)==7:break
        plan.extend((k,i) for i in basis)
    return np.array(plan)
def orthogonal():
    # Equal-cost reference schedule: seven independent rows of an eight-row orthogonal design.
    a=np.array([[(-1)**((int(i)&j).bit_count()) for j in range(1,8)] for i in range(7)])
    ids=[int(np.flatnonzero((words==row).all(1))[0]) for row in a]
    return np.array([(k,i) for k in range(8) for i in ids])
def choice(est):
    site=int(np.argmax(np.round(abs(est).sum(1),12)));s=np.where(est[site]>=0,1,-1)
    return site,int(np.flatnonzero((words==s).all(1))[0])
def simulator(phase,seed,blocks):
    # Generate independent specimens from the simulator's exact enumerated distribution.
    q=mass(phase);rng=np.random.default_rng(seed)
    return rng.choice(256,(blocks,56),p=q/q.sum())
def run(q,parent,plan,specimens):
    prior=correlations(parent);actual=correlations(q);oracle=.5+abs(actual).sum(1).max()/14
    geom=np.tile(np.eye(7),(8,1,1));rhs=prior.copy();total=0;regret=0;stages=[]
    for n,world in enumerate(specimens,1):
        est=np.linalg.solve(geom,rhs[:,:,None])[:,:,0];k,i=choice(est)
        if int(np.sqrt(n))**2==n:ks,vs=plan.T
        else:ks=np.full(56,k);vs=np.full(56,i)
        # The learner receives only its paid reading and number of correct absolute answers.
        observed=B[world,ks]
        answers=words[vs]*((2*observed-1)[:,None]);earn=(answers==sign[world,1:]).sum(1)
        for j in np.unique(ks):
            mask=ks==j;v=words[vs[mask]];geom[j]+=v.T@v;rhs[j]+=v.T@(2*earn[mask]-7)
        total+=earn.sum()/7;regret+=sum(oracle-(.5+(actual[ks]*words[vs]).sum(1)/14))
        if n in (1,4,16,64,256):
            infer=np.linalg.solve(geom,rhs[:,:,None])[:,:,0];j,h=choice(infer)
            stages.append(dict(jobs=n*56,expected_rate=oracle-regret/(56*n),earned_rate=total/(56*n),
                               issued_value=.5+actual[j]@words[h]/14,oracle=oracle,probe=j,estimated=infer.tolist()))
    return stages
def main():
    previous=json.loads((D.parent/'cycle-319/replication.json').read_text())
    out=[]
    for row in [r for r in previous if r['source']=='random']:
        seed=row['seed'];gen=row['trajectory'][1]['models']['science']['genome'];parent=distribution(gen)
        learned=design(correlations(parent));wire=learned.astype(np.uint8).tobytes()
        child=np.frombuffer(wire,np.uint8).reshape(56,2)
        for phase in range(3):
            w=mass(phase);q=w/w.sum();worlds=simulator(phase,32000+seed*4+phase,256)
            for name,plan in [('learned',child),('fixed',orthogonal())]:
                stages=run(q,parent,plan,worlds)
                out.append(dict(seed=seed,phase=phase,method=name,stages=stages,
                    calibration_private_value=float(np.mean(.5+(correlations(q)[plan[:,0]]*words[plan[:,1]]).sum(1)/14))))
    (D/'earnings.json').write_text(json.dumps(out)+'\n')
    for name in ('learned','fixed'):
        for ph in range(3):
            rs=[r for r in out if r['method']==name and r['phase']==ph]
            print(name,ph,[round(np.mean([r['stages'][-1][k] for r in rs]),5) for k in ('oracle','expected_rate','issued_value')],round(np.mean([r['calibration_private_value'] for r in rs]),5))
if __name__=='__main__':main()
