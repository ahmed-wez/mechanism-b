"""Strategic amendment disclosure to a successor with revisable scientific decisions."""
from pathlib import Path
from functools import lru_cache
import json,sys
import numpy as np
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'cycle-296'))
from future_readings import exact_physical_weights,W,pc
from scipy.optimize import linprog
def study(row):
    law=np.array(row['model']);held=exact_physical_weights()
    val=row['future_fit'];targetval=row['future_target']
    @lru_cache(None)
    def cell(m,v):
        ws=W[(W&m)==v];n=law[ws]
        pv=[];hv=[]
        for j in range(8):
            s=255^W[:,None]^ws^(255*(ws>>j&1))
            # Exact integer products can exceed int64, split into two limbs.
            z=np.array(val,dtype=np.int64)[s]
            pv.append((z%65536@n).astype(object)+(z//65536@n).astype(object)*65536)
            hv.append(pc[s]@n)
        return np.array(pv,dtype=object),np.array(hv)
    rows=[]
    for group in [1<<i for i in range(8)]+[255]:
        for kind in ['private','beneficiary']:
            js=[j for j in range(8) if group>>j&1];route={}
            @lru_cache(None)
            def plan(m,v):
                pv,hv=cell(m,v);p=pv[js].sum(axis=0);h=hv[js].sum(axis=0)
                a,b=(p,h) if kind=='private' else (h,p)
                cand=np.flatnonzero(a==max(a));act=int(cand[np.argmax(b[cand])])
                best=(int(a[act]),int(b[act]));route[m,v]=(-1,act)
                if m.bit_count()<2:
                    for i in range(8):
                        bit=1<<i
                        if bit&m:continue
                        l=plan(m|bit,v);r=plan(m|bit,v|bit);pair=(l[0]+r[0],l[1]+r[1])
                        if pair>best:best=pair;route[m,v]=(i,0)
                return best
            plan(0,0);acts=[]
            for w in range(256):
                m=v=0
                while route[m,v][0]>=0:
                    b=1<<route[m,v][0];m|=b;v=w&m
                acts.append(route[m,v][1])
            def evaluate(law,V):
                den=int(sum(law));out=[]
                for j in range(8):
                    p=h=0
                    for w,n in enumerate(law.tolist()):
                        s=255^acts[w]^w^(255*(w>>j&1))
                        p+=n*V[s];h+=n*s.bit_count()
                    out.append(dict(science=p/(20*den**2),clients=h/den,raw_clients=h,raw_science=str(p)))
                return out
            rows.append(dict(group=group,kind=kind,fit=evaluate(law,val),target=evaluate(held,targetval),acts=bytes(acts).hex(),
                             route={f'{m},{v}':q for (m,v),q in route.items()}))
    pool=16;P=list(range(0,16,2));H=list(range(1,16,2))
    # One message per anchor, silent receiver uses uniform-prior private best response.
    def assess(policy,outside):
        violations=[];indifferent=[]
        for j,i in enumerate(policy):
            u=lambda k:rows[k]['fit'][j]['raw_clients']
            alts=[policy[k] for k in range(8) if k!=j]+[outside[j]]
            violations.append(max(0,max(map(u,alts))-u(i)))
            indifferent.append(sum(u(k)==u(i) for k in alts))
        return dict(max_deviation=max(violations)/int(sum(law)),strictly_profitable_types=sum(x>0 for x in violations),
                    indifferent=indifferent,fit_science=np.mean([rows[i]['fit'][j]['science'] for j,i in enumerate(policy)]),
                    target_science=np.mean([rows[i]['target'][j]['science'] for j,i in enumerate(policy)]),
                    target_clients=np.mean([rows[i]['target'][j]['clients'] for j,i in enumerate(policy)]))
    def design(outside):
        # Maximize private payoff over mixtures of the 18 executable plans for each report.
        # Constraints permit lying or declining to participate.
        n=len(rows);J=8
        h=np.array([[r['fit'][j]['clients'] for r in rows] for j in range(J)])
        p=np.array([[r['fit'][j]['science'] for r in rows] for j in range(J)])
        A=[];b=[]
        for j in range(J):
            for k in range(J):
                if j==k:continue
                a=np.zeros((J,n));a[k]=h[j];a[j]=-h[j];A.append(a.ravel());b.append(0)
            a=np.zeros((J,n));a[j]=-h[j];A.append(a.ravel());b.append(-h[j,outside[j]])
        res=linprog(-p.ravel()/J,A_ub=A,b_ub=b,A_eq=np.kron(np.eye(J),np.ones(n)),b_eq=np.ones(J),bounds=(0,None),method='highs')
        assert res.success
        x=res.x.reshape(J,n)
        g=x@h.T
        assert all(g[j,j]>=max(max(g[:,j]),h[j,outside[j]])-1e-8 for j in range(J))
        return dict(fit_science=-res.fun,target_science=sum(x[j,k]*r['target'][j]['science']/J for j in range(J) for k,r in enumerate(rows)),
                    shares=x.tolist())
    return dict(n=row['n'],paid=row['paid'],plans=rows,pool=assess([pool]*8,[pool]*8),
                private=assess(P,[pool]*8),beneficiary=assess(H,[pool]*8),self_private=assess(P,H),
                committed=design([pool]*8),self_committed=design(H))
if __name__=='__main__':
    src=json.loads((HERE.parent/'cycle-296/results.json').read_text());rs=[]
    for row in src:
        r=study(row);rs.append(r)
        print(r['n'],r['paid'],r['private']['strictly_profitable_types'],r['self_private']['strictly_profitable_types'],
              [round(r[k]['fit_science'],5) for k in ('pool','beneficiary','private','committed','self_committed')],flush=True)
    (HERE/'results.json').write_text(json.dumps(rs)+'\n')
