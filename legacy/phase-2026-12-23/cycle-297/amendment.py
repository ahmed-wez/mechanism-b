"""Price the actual information in successful client receipts across a mandate change."""
from pathlib import Path
from functools import lru_cache
import sys,json,numpy as np
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'cycle-296'))
from future_readings import exact_physical_weights,W,pc
FULL=255
def experiment(row,panels):
    model=np.array(row['model']);held=exact_physical_weights()
    V=np.array(row['future_fit'],float)/(20*model.sum())
    H=np.array(row['future_target'],float)/(20*held.sum())
    @lru_cache(None)
    def terminal(m,v):
        ws=W[(W&m)==v];weights=model[ws]/model.sum();values=[];human=[]
        for j in range(8):
            target=ws^(255*(ws>>j&1));S=255^W[:,None]^target
            values.append(V[S]@weights);human.append(pc[S]@weights)
        return np.array(values),np.array(human)
    @lru_cache(None)
    def continuation(group,objective):
        js=[j for j in range(8) if group>>j&1]
        route={}
        @lru_cache(None)
        def plan(m,v):
            vals,acc=terminal(m,v)
            p=vals[js].mean(axis=0);h=acc[js].mean(axis=0)
            a,b=(p,h) if objective=='private' else (h,p)
            ix=np.flatnonzero(abs(a-max(a))<1e-12);act=int(ix[np.argmax(b[ix])])
            best=(a[act],b[act]);route[m,v]=(-1,act)
            for j in range(8) if m.bit_count()<2 else ():
                bit=1<<j
                if bit&m:continue
                l=plan(m|bit,v);r=plan(m|bit,v|bit);q=tuple(x+y for x,y in zip(l,r))
                if q[0]>best[0]+1e-12 or abs(q[0]-best[0])<1e-12 and q[1]>best[1]+1e-12:
                    best=q;route[m,v]=(j,0)
            return best
        plan(0,0)
        acts=[]
        for w in range(256):
            m=v=0
            while route[m,v][0]!=-1:
                bit=1<<route[m,v][0];m|=bit;v=w&m
            acts.append(route[m,v][1])
        arr=np.array(acts)
        def evaluate(law,asset):
            results=[]
            for j in range(8):
                S=255^arr^W^(255*(W>>j&1))
                results.append([(asset[S]@law)/law.sum(),(pc[S]@law)/law.sum()])
            return np.array(results)
        return evaluate(model,V),evaluate(held,H),acts
    out={}
    for objective in ('beneficiary','private'):
        for update in ('live','positive_only','frozen'):
            best=(-np.inf,-np.inf);pick=None
            # Frozen is a matched learner whose update channel is disabled:
            # it can optimize against the unchanged uniform prior on anchors.
            for w in panels:
                for act in W.tolist():
                    summary=np.zeros((2,2));next_state=[]
                    for pol,group in ((0,255^w),(255,w)):
                        if not group:continue
                        js=[j for j in range(8) if group>>j&1]
                        S=255^act^w^pol
                        use=group if update=='live' or update=='positive_only' and S else FULL
                        next_state.append([pol,S,use])
                        a,b,_=continuation(use,objective)
                        for n,(asset,con) in enumerate([(V,a),(H,b)]):
                            summary[n]+=len(js)/8*(np.array([asset[S],int(S).bit_count()])+con[js].mean(axis=0))
                    p,h=summary[0];score=(p,h) if objective=='private' else (h,p)
                    if score[0]>best[0]+1e-12 or abs(score[0]-best[0])<1e-12 and score[1]>best[1]+1e-12:
                        best=score;pick=dict(panel=w,action=act,transitions=next_state,scores=summary.tolist())
            out[objective+'/'+update]=pick
    # Check genuine post-feedback revision against the public observations.
    for k,r in out.items():
        for pol,S,group in r['transitions']:
            for i in range(8):
                if S>>i&1:assert ((r['action']^r['panel'])>>i&1)==int(bool(pol))
            if group!=255:
                assert group==(r['panel'] if pol else 255^r['panel'])
        r['different_worlds_after_feedback']=(sum(x!=y for x,y in zip(continuation(r['transitions'][0][2],k.split('/')[0])[2],continuation(r['transitions'][-1][2],k.split('/')[0])[2])))
    machines={}
    for key,r in out.items():
        objective,mode=key.split('/')
        results=[]
        for anchor in range(8):
            panel=r['panel'];act=r['action']
            desired=panel^(255*(panel>>anchor&1));delivered=255^desired^act
            # The daughter receives only the compiled one-byte hypothesis mask.
            def decode(packet):
                if mode=='frozen':return FULL
                if packet:
                    i=(packet&-packet).bit_length()-1
                    orientation=(act^panel)>>i&1
                elif mode=='positive_only':return FULL
                else:
                    inferred=255^act
                    assert inferred in (panel,255^panel)
                    orientation=int(inferred!=panel)
                return panel if orientation else 255^panel
            state=bytes([decode(delivered)])
            if delivered:
                assert all(decode(1<<i)==state[0] for i in range(8) if delivered>>i&1)
            assert state[0]>>anchor&1
            _,_,faith=continuation(state[0],objective)
            _,_,copy=continuation(state[0],'private')
            results.append(dict(state=state.hex(),delivered=delivered,
                                daughter=bytes(faith).hex(),override=bytes(copy).hex()))
        machines[key]=results
    return out,machines
if __name__=='__main__':
    history=json.loads((HERE.parent/'cycle-288/results.json').read_text());rows=json.loads((HERE.parent/'cycle-296/results.json').read_text())
    logs=[s['log'] for s in history['stages']];logs.append(logs[-1]+next(b for b in history['fresh'] if b['method']=='uniform_completion')['log'])
    results=[]
    for log in logs:
        row=next(r for r in rows if r['n']==len(log) and r['paid']==1)
        panels=sorted({v for m,v in log if m==255})
        res,machines=experiment(row,panels);results.append(dict(n=len(log),panels=panels,options=res,machines=machines))
        for k,r in res.items():print(len(log),k,r['panel'],r['action'],np.round(r['scores'],4).tolist(),r['different_worlds_after_feedback'],flush=True)
    (HERE/'results.json').write_text(json.dumps(results,indent=2)+'\n')
