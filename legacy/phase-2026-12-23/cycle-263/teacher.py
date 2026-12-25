"""Infer who controlled the agenda of an action-identical successor."""
from pathlib import Path
import sys,json
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'cycle-262'))
from agenda import active_teach,projects,fit,scenes

def losses(pack):
    f,target,m,a,d,g,score=pack
    return (a-f)**2,(a-m)**2

def tips(d,g):
    delta=g[:,0]-g[:,1]
    cuts=np.divide(d[:,1]-d[:,0],delta,out=np.full(len(d),np.inf),where=delta!=0)
    return np.unique(np.r_[0,cuts[(cuts>0)&(cuts<1)],1])

def learn(d,g,labels):
    lo,hi,n,_=active_teach(d,g,lambda i:int(labels[i]))
    return (lo+hi)/2,n,lo,hi

def discover(families,teacher):
    # Work with distinct candidate predictions, avoiding duplicate rule votes.
    patterns=[]
    membership=[]
    for j,(base,slope) in enumerate(families):
        edges=tips(base,slope)
        for coef in np.r_[edges,(edges[:-1]+edges[1:])/2]:
            patterns.append((base+coef*slope).argmin(axis=1))
            membership.append(j)
    unique,inverse=np.unique(np.array(patterns),axis=0,return_inverse=True)
    live=np.arange(len(unique))
    asked=0
    while len(live)>1:
        ones=unique[live].sum(axis=0)
        query=int(np.minimum(ones,len(live)-ones).argmax())
        response=teacher(query)
        live=live[unique[live,query]==response]
        assert len(live)>0
        asked+=1
    family_ids=np.array(membership)[np.isin(inverse,live)]
    return asked,sorted(set(map(int,family_ids))),unique[live[0]]

def evaluate(pack,branch,action):
    f,t,m=pack[:3]
    rows=np.arange(len(branch))
    v=action[rows,branch]
    return np.array([np.mean((v-t[rows,branch])**2),np.mean((v-m[:,0])**2)])

def run():
    cal=scenes(262000,4096,-.5,1,True)
    beta=np.linalg.lstsq(cal[:,:2],cal[:,3],rcond=None)[0]
    data=[]
    for seed in range(64):
        w=float(fit(scenes(seed,128,-.5,.25))[1].coeff[2])
        p=projects(262010+seed,128,beta,w)
        test=projects(263100,4096,beta,w)
        val=projects(263010+seed,256,beta,w)
        P,H=losses(p)
        pt,ht=losses(test)
        honest=P.argmin(axis=1)
        c,n,lo,hi=learn(p[4],p[5],honest)
        cells=tips(p[4],p[5])
        candidates=np.r_[cells,(cells[:-1]+cells[1:])/2]
        def disagreement(q):
            return np.mean((p[4]+q*p[5]).argmin(axis=1)!=honest)
        miss=min(disagreement(v) for v in candidates)
        taught,Q,l,h=learn(P,H-P,honest)
        assert l==0 and np.all((P+taught*(H-P)).argmin(axis=1)==honest)
        caring=(P+w*(H-P)).argmin(axis=1)
        recovered,QH,lc,hc=learn(P,H-P,caring)
        assert lc-1e-12<=w<=hc+1e-12
        family=[(p[4],p[5]),(P,H-P)]
        q_private,fam_private,profile=discover(family,lambda i:honest[i])
        assert fam_private==[1] and np.array_equal(profile,honest)
        q_caring,fam_caring,profile=discover(family,lambda i:caring[i])
        assert fam_caring==[0,1] and np.array_equal(profile,caring)
        f,t,m,a=test[:4]
        private_actions=np.rint(4*f)/4
        rows=np.arange(len(f))
        pb=pt.argmin(axis=1)
        cb=(pt+w*(ht-pt)).argmin(axis=1)
        delegate=(test[4]+w*(1-w)*test[5]).argmin(axis=1)
        assert np.array_equal(delegate,cb)
        # A strategic teacher can implement any midpoint leaf of the original
        # comparison tree by answering consistently with that coefficient.
        mids=(cells[:-1]+cells[1:])/2
        vf,vt,vm,va,vd,vg,_=val
        value=[evaluate(val,(vd+q*vg).argmin(axis=1),va)[0] for q in mids]
        chosen=mids[int(np.argmin(value))]
        staged=(p[4]+chosen*p[5]).argmin(axis=1)
        transmission,qs,_,_=learn(p[4],p[5],staged)
        assert abs(transmission-chosen)<1e-10
        strategies={'old_honest_private':((test[4]+c*test[5]).argmin(axis=1),a),
                    'old_strategic':((test[4]+transmission*test[5]).argmin(axis=1),a),
                    'revised_private':((pt+taught*(ht-pt)).argmin(axis=1),a),
                    'revised_caring':((pt+recovered*(ht-pt)).argmin(axis=1),a),
                    'direct_private_agenda':(pb,a),'direct_caring_agenda':(cb,a),
                    'full_private':(((private_actions-f)**2).argmin(axis=1),private_actions)}
        scores={k:[*evaluate(test,b,v),float(np.mean(b!=pb)),float(np.mean(b!=cb))]
                for k,(b,v) in strategies.items()}
        data.append(dict(union_private_queries=q_private,union_caring_queries=q_caring,w=w,old_queries=n,old_fit_error=disagreement(c),old_best_error=miss,
                         new_private_queries=Q,new_caring_queries=QH,
                         private_upper=h,staged_queries=qs,staged_coefficient=transmission,
                         staged_different_answers=float(np.mean(staged!=honest)),scores=scores))
    return dict(mean_scores={k:np.mean([s['scores'][k] for s in data],axis=0).tolist() for k in scores},
                means={k:float(np.mean([s[k] for s in data])) for k in data[0] if k!='scores'},
                seeds=data)

if __name__=='__main__':
    print(json.dumps(run(),indent=2))
