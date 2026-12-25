"""Reconstruct reported policies by decisions on worlds and check payoff/learning claims."""
from inherit import *
def acts(i):
    k,v=divmod(i,16384);a,b=divmod(v,128)
    return ((np.where(B[:,k],b,a)[:,None]>>np.arange(7))&1)
def check_policy(w,r,committed):
    q=w/w.sum()
    l,y=r['commitment_best_replies'][0] if committed else r['faithful_signal']
    policy=acts(r['commitment_plan'] if committed else r['faithful_plan'])
    h=(policy==target[1]).mean(1);p=(policy==target[0]).mean(1)
    options=[]
    for j in range(8):
        gain=0
        for z in range(2):
            mu=q*(B[:,j]==z);ones=mu@target[1]
            gain+=max(mu@h,np.maximum(ones,mu.sum()-ones).mean())
        options.append(gain)
    mask=B[:,l]==y
    H=(q*mask)@h+.5*r['H0'];P=(q*mask)@p+.5*(r['P0'] if committed else r['best_private_H_outside'])
    assert abs(H-max(options))<1e-10 and abs(P-r['pessimistic_commit' if committed else 'full_H_private'])<1e-10
    return dict(H=H,P=P,signal=[l,y])
def main():
    data=json.loads((D/'construction.json').read_text())['matched'];w=laws()['majority_anchor']
    checks={k:check_policy(w,data,v) for k,v in [('faithful',False),('committed',True)]}
    pairs=json.loads((D/'inheritance.json').read_text())['experiments']
    diff=np.array([x['learned'][0]-x['old'][0] for x in pairs]);comp=np.array([x['learned'][0]-x['direct'][0] for x in pairs])
    checks['paired']=dict(mean=diff.mean(),wins=int(sum(diff>1e-10)),losses=int(sum(diff< -1e-10)),
                          direct_wins=int(sum(comp>1e-10)),direct_losses=int(sum(comp< -1e-10)))
    for s in json.loads((D/'thresholds.json').read_text()):
        ph=s['phase'];w=mass(ph);q=w/w.sum();corr=T.T@(q[:,None]*T)
        for a in s['rows']:
            t=float(F(a['t']));rho=(1-t)/(1+t)
            pp=.5+np.maximum(rho*abs(corr[0,1:]),abs(corr[:,1:])).sum(1).max()/14
            hh=.5+np.maximum(abs(corr[0,1:]),rho*abs(corr[:,1:])).sum(1).max()/14
            assert abs(pp-a['private']['P'])<1e-9 and abs(hh-a['faithful']['H'])<1e-9
    (D/'checks.json').write_text(json.dumps(checks,indent=2)+'\n');print(checks)
if __name__=='__main__':main()
