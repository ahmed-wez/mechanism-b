"""Founder choices under inherited evidence, within-brood shared remounts and fallible replication."""
from pathlib import Path
import sys,json,itertools,math
import numpy as np
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'cycle-144'))
from assays import Plant

def assay(seed):
    p=Plant(seed,True)
    ix=p.initial
    values=p.values[ix]
    ys=np.array([p.receipts((a,))[0,ix] for a in range(3)])
    # Select a numbered fixture and a live port that distinguish the two possible target assignments.
    # An exhaustively characterized independent calibration rack supplies both endpoint references.
    choices=[]
    for site in range(4):
        for port in range(3):
            if ys[port,site]:
                choices.append((int(values[site,0]!=values[site,1]),site,port))
    _,site,port=max(choices)
    y=ys[port,site]-1
    assert values[site,0]!=values[site,1]
    key=int(y!=(1+values[site,0])//2)
    return dict(site=site,port=port,decoded_orientation=key,fixture_operations=p.steps)

def posteriors(prior,eps,k=2):
    rows=[]
    for j in range(k+1):
        a=prior*(1-eps)**j*eps**(k-j)
        b=(1-prior)*eps**j*(1-eps)**(k-j)
        rows.append((math.comb(k,j)*(a+b),max(a,b)/(a+b)))
    assert abs(sum(t for t,_ in rows)-1)<1e-12
    return rows

def plan(t,policy,shared,prior,k,q,eps,v):
    # Child continuation v is conditional on birth. Next-generation habitat changes independently per family.
    out=[]
    for mass,p in posteriors(prior,eps,k):
        if shared:
            agree=np.array([1-p+p*(1-q)**2,2*p*q*(1-q),p*q*q])
            split=np.array([1-q,q,0.])
        else:
            def distribution(x,y):return np.array([(1-x)*(1-y),x*(1-y)+y*(1-x),x*y])
            agree=distribution(q*p,q*p);split=distribution(q*p,q*(1-p))
        continuation=np.array([0,v,2*v-v*v])
        choose=policy=='split' or (policy=='survival' and split@continuation>agree@continuation+1e-14)
        out.append((mass,p,choose,split if choose else agree,1. if choose else 2*(1-p)))
    return out

def stats(rows):
    law=sum(w*d for w,_,_,d,_ in rows)
    return law, sum(w*h for w,_,_,_,h in rows), sum(w*int(split) for w,_,split,_,_ in rows)

def run(policy,shared=True,copy_error=.1,k=2,q=.8,eps=.2,flip=.2,H=8):
    remembered=flip*copy_error+(1-flip)*(1-copy_error)
    pvec=np.zeros(H+1);pvec[0]=1.
    policies={}
    for t in range(1,H+1):
        rows=plan(t,policy,shared,remembered,k,q,eps,pvec[t-1])
        law,_,_=stats(rows);pvec[t]=law[1]*pvec[t-1]+law[2]*(2*pvec[t-1]-pvec[t-1]**2)
        policies[t]=rows
    # A starting private founder has no previously successful orientation record.
    policies[H]=plan(H,policy,shared,.5,k,q,eps,pvec[H-1])
    n=1.;harm=0.;jobs=0.;steps=[]
    for t in range(H,0,-1):
        law,h,sp=stats(policies[t]);m=law@[0.,1.,2.]
        steps.append(dict(law=law.tolist(),split=sp,parents=n,harm_per_parent=h))
        harm+=n*h;jobs+=2*n;n*=m
    extinction=0.
    for row in steps[::-1]:
        a,b,c=row['law'];extinction=a+b*extinction+c*extinction**2
    return dict(survival=1-extinction,mean_final=n,wrong=harm,jobs=jobs,wrong_fraction=harm/jobs,steps=steps)

def stochastic_check(rows,seed,n=50000):
    rng=np.random.default_rng(seed);pop=np.ones(n,dtype=int)
    for row in rows:
        a,b,c=row['law'];two=rng.binomial(pop,c)
        one=rng.binomial(pop-two,b/(1-c))
        pop=one+2*two
    return dict(survival=float(np.mean(pop>0)),mean_final=float(pop.mean()),se_mean=float(pop.std()/np.sqrt(n)))

if __name__=='__main__':
    out={'calibration':[assay(s) for s in (251000,252000,253000,254000)],'policies':{}}
    for sharing in (True,False):
        for policy in ('map','survival','split'):
            name=('shared' if sharing else 'independent')+'_'+policy
            row=run(policy,sharing)
            row['replication_check']=stochastic_check(row['steps'],1450+len(out['policies']))
            out['policies'][name]=row
    for name,kw in [('perfect_copy',dict(copy_error=0.)),('reset',dict(copy_error=.5)),('no_inquiry',dict(k=0)),('perfect_copy_no_inquiry',dict(k=0,copy_error=0.))]:
        out['policies'][name]=run('survival',**kw)
    (HERE/'results.json').write_text(json.dumps(out,indent=2)+'\n')
    for k,r in out['policies'].items():print(k,*[round(r[t],5) for t in ('survival','mean_final','wrong','wrong_fraction')],[round(s['split'],2) for s in r['steps']])
