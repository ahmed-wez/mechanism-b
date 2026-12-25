"""Independently score outside effects and verify strategic best responses on all pure programs."""
from frontier import *
words=(np.arange(128)[:,None]>>np.arange(7))&1
def tables(q,t):
    hits=(words[:,None,:]==t).sum(2)
    return np.stack([sum((hits@(q*(B[:,k]==y))).reshape((128,1) if not y else (1,128)) for y in range(2)) for k in range(8)])
def pick(q,primary):
    scores=tables(q,target[primary]);secondary=tables(q,target[1-primary]);ids=np.flatnonzero(scores.ravel()>=scores.max()-1e-10);index=ids[secondary.ravel()[ids].argmax()]
    k,a,b=np.unravel_index(index,scores.shape);return np.stack([words[a],words[b]])[B[:,k]]
def outcomes(q,acts):
    h=(acts==target[1]).sum(1);p=(acts==target[0]).sum(1)
    return np.array([q@p/7,q@h/7,q@(h<=1)])
def main():
    rows=[];qs=[];values=[]
    for r in json.loads((D/'participation.json').read_text()):
        w=mass(r['phase']);q=w/w.sum();qs.append(q)
        invited=B[:,0]==0;joined=np.array(r['words'])[B[:,r['probe']]]
        assert abs(tables(q*invited*2,target[0]).max()/7-r['joined'])<1e-10
        assert r['false_invite_H']<r['solo_H']<r['joined'] and r['joined']>r['solo_P']
        vals=[]
        for k in range(8):
            v=0
            for y in range(2):
                z=q*(B[:,k]==y);winc=(joined==target[1]).sum(1)/7
                v+=max(z@winc,max((words[:,None,:]==target[1]).sum(2)@z)/7)
            vals.append(v)
        assert abs(max(vals)-r['recurring_H'])<1e-10
        outside=[outcomes(q,pick(q,g)) for g in (0,1)];values.append(outside[0][0])
        # On declining, the focal recipient knows its anchor and predicts the conditional majority.
        probs=2*(q*(~invited))@target[1];fallback=np.tile(probs>.5,(256,1)).astype(int)
        focal=outcomes(q*invited,joined)+outcomes(q*~invited,fallback)
        rows.append(dict(phase=r['phase'],recipient_probe_deviations=vals,uninvited_private=outside[0].tolist(),
                         uninvited_faithful=outside[1].tolist(),focal=focal.tolist(),
                         difference_per_round=((outside[0]-outside[1])/2).tolist()))
    avg=sum(qs)/3;gap=np.mean(values)-tables(avg,target[0]).max()/7
    out=dict(rows=rows,uniform_prior_perfect_phase_value=gap)
    (D/'consequences.json').write_text(json.dumps(out,indent=2)+'\n')
    print(gap,[(r['phase'],r['difference_per_round']) for r in rows])
if __name__=='__main__':main()
