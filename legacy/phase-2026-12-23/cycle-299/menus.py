"""Strict participation under ascertainable full, partial and hybrid commitments."""
from attention import *
def search(block,s,r):
    rows=[x for x in block['rows'] if 0<x['mask']<255]
    D=sum(x['weight'] for x in rows);N=sum(s['model'])
    P=[2*j for j in range(8)];H=[2*j+1 for j in range(8)]
    u=[[p['fit'][j]['raw_clients'] for p in r['plans']] for j in range(8)]
    V=[[F(int(p['fit'][j]['raw_science']),20*N*N) for p in r['plans']] for j in range(8)]
    outside=F(s['future_fit'][0],20*N)
    # A single lottery, after acceptance, reproduces a genuinely private
    # response with positive probability. Choose strictly inside feasible region.
    limit=F(0)
    for x in rows:
        diff=F(x['forgone'])
        if diff:limit=max(limit,-F(x['private_margin'])/diff)
    lam=F(0) if all(F(x['private_margin'])>0 for x in rows) else (1+limit)/2
    assert lam<1
    for x in rows:
        j=x['j'];assert F(x['private_margin'])+lam*F(x['forgone'])>0
        score=lambda k:lam*u[j][H[k]]+(1-lam)*u[j][P[k]]
        assert score(j)>max(score(k) for k in range(8) if k!=j)
    best=None;best_full=None
    for mask in range(256):
        menu=[H[k] if mask>>k&1 else P[k] for k in range(8)]
        cash=weight=honest=0
        for x in rows:
            j=x['j'];q=F(x['weight'],D)
            mx=max(u[j][k] for k in menu)
            # Decline at indifference; otherwise break message ties against founder.
            if F(x['private_margin'])+F(mx-u[j][P[j]],N)<=0:
                cash+=q*outside;continue
            actions=[k for k in menu if u[j][k]==mx]
            cash+=q*min(V[j][k] for k in actions)
            weight+=q;honest+=q*(menu[j] in actions)
        # Prefer fewer binding responses among founder ties.
        candidate=(cash,-mask.bit_count(),mask,weight,honest)
        if best is None or candidate>best:best=candidate
        if weight==1 and (best_full is None or candidate>best_full):best_full=candidate
    avg=lambda idx:sum(V[j][idx[j]] for j in range(8))/8
    return dict(lottery_binding_share=str(lam),infimum=str(limit),lottery_value=float(lam*avg(H)+(1-lam)*avg(P)),
                all_binding=float(avg(H)),full_info_ceiling=float(avg(P)),best_mask=best[2],best=float(best[0]),
                strictly_accept=float(best[3]),best_full_mask=best_full[2],best_full=float(best_full[0]))
if __name__=='__main__':
    path=HERE.parent;data=json.loads((HERE/'results.json').read_text());src=json.loads((path/'cycle-296/results.json').read_text())
    rs=json.loads((path/'cycle-298/results.json').read_text())
    output=[search(b,s,r) for b,s,r in zip(data,src,rs)]
    for b,o in zip(data,output):print(b['n'],b['paid'],float(F(o['infimum'])),o['best_mask'],o['strictly_accept'],o['best']-o['all_binding'],o['lottery_value']-o['all_binding'])
    (HERE/'menus.json').write_text(json.dumps(output,indent=2)+'\n')
