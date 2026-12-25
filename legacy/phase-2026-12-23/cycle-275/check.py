"""Independent leaf replay for all four calibration branches of the first commission."""
import numpy as np
import pooling as p
models=np.array([p.prob(p.calibrated(n,17001+n)) for n in range(2)])
physical=np.array([p.prob(p.truth(t)) for t in [[170,204,136,240],[240,160,192,204]]])
data=p.build(models,physical,p.calibration(models))
sets=[list(range(4)),list(range(4,8))]
world=np.arange(256)
def transcripts(route):
    j,i,k=route;y=(world>>j)&1
    return 2*y+((world>>np.where(y,k,i))&1)
labels=np.array([transcripts(route) for route in p.routes])
for branch in [(0,0),(0,1),(1,0),(1,1)]:
    rec=data[branch];f,t,lead=p.sequential(rec,sets)
    observed=transcripts(lead); totals=np.zeros((2,2))
    for bit in range(4):
        use=observed==bit
        if not use.any():continue
        payoff=np.zeros((len(labels),2,2))
        for z in range(4):
            mask=(labels==z)&use
            counts=(mask*rec['q'])@p.TABLES
            mass=mask@rec['q']
            decisions=2*counts>mass[:,None]+2e-13
            for e,weights in enumerate([rec['q'],rec['r']]):
                ones=(mask*weights)@p.TABLES
                right=np.where(decisions,ones,(mask@weights)[:,None]-ones)
                for s,ids in enumerate(sets):
                    payoff[:,e,s]+=right[:,ids].sum(axis=1)/4
        a=payoff[:,0,1];ties=np.flatnonzero(a>=max(a)-1e-12)
        # Identical fitted payoff ties can differ on the deployment law. Verify
        # fitted optimality by direct world sums; production chooses its first tie.
        pick=ties[payoff[ties,0,0].argmax()]
        totals+=payoff[pick]
    assert np.allclose(totals[0],f,rtol=0,atol=1e-10)
print('Checked all follower routes by direct specimen replay on four calibration branches.')
