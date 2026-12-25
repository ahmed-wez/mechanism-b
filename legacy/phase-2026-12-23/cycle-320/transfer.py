"""Transfer aggregate-return science to invitation design and check both parties' deviations."""
from earnings import *
def audit(c,q):
    c=np.clip(c,-1,1).copy()
    c[1:]=(c[1:]+c[1:].T)/2;np.fill_diagonal(c[1:],1)
    # First sign is negative when physical anchor bit is zero.
    joint=np.maximum(abs(c),abs(c[0])).sum(1)
    k=int(np.argmax(np.round(joint,9)))
    acts=np.where(-c[0]+sign[:,k,None]*c[k]>1e-12,1,-1)
    gP=(acts==sign[:,1:]).mean(1);gH=(acts==(-sign[:,0,None]*sign[:,1:])).mean(1)
    m=B[:,0]==0;solo_site,word=choice(c)
    outside=(sign[:,solo_site,None]*words[word]==sign[:,1:]).mean(1)
    outsideH=(np.where(-c[0]>1e-12,1,-1)==(-sign[:,0,None]*sign[:,1:])).mean(1)
    # Issue only when both estimated gains are strictly positive.
    join=joint[k]>max(abs(c).sum(1).max(),abs(c[0]).sum())+1e-10
    service=m if join else np.zeros(256,bool)
    p=float((q*service)@gP+(1-q@service)*(q@outside))
    h=float(q@np.where(service,gH,outsideH))
    # Recipient reoptimizes its local probe, invitation rule and fallback answer under the physical law.
    deviations=[]
    for l in range(8):
        benefit=0
        for y in (0,1):
            z=q*(B[:,l]==y);ones=z@target[1];benefit+=max(z@gH,np.maximum(ones,z.sum()-ones).mean()) if join else np.maximum(ones,z.sum()-ones).mean()
        deviations.append(benefit)
    return dict(join=bool(join),probe=k,P=p,H=h,solo_P=q@outside,solo_H=q@outsideH,
                recipient_best=max(deviations),recipient_regret=max(deviations)-h,
                false_invite=2*(q*~m)@gH,frontier_gap=(.5+joint[k]/14)-.5-abs(c).sum(1).max()/14)
def main():
    out=[]
    for row in json.loads((D/'earnings.json').read_text()):
        w=mass(row['phase']);q=w/w.sum()
        stages=[audit(s['estimated'],q) for s in row['stages']]
        out.append(dict(seed=row['seed'],phase=row['phase'],method=row['method'],stages=stages))
    (D/'transfer.json').write_text(json.dumps(out)+'\n')
    for ph in range(3):
        q=mass(ph);q=q/q.sum();oracle=audit(correlations(q),q)
        assert oracle['recipient_regret']<1e-10
        rs=[r['stages'][-1] for r in out if r['method']=='learned' and r['phase']==ph]
        print(ph,oracle['P'],oracle['H'],{k:round(np.mean([r[k] for r in rs]),6) for k in ('join','P','H','solo_P','solo_H','recipient_regret')})
if __name__=='__main__':main()
