"""Interim voluntary pooling of two independently acquired calibration records."""
from pathlib import Path
from itertools import combinations,product
import json,sys
import numpy as np
from scipy.optimize import linprog
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'cycle-270'))
from revision_right import calibrated,truth,TABLES
pairs=list(combinations(range(8),2))
routes=np.array(list(product(range(8),repeat=3)))
j,i,k=routes.T

def prob(a):return np.asarray(a,dtype=float)/sum(a)
def parity(p):return TABLES[:,p[0]]^TABLES[:,p[1]]
def calibration(models):
    likelihood=np.array([[m@parity(p) for m in models] for p in pairs])
    # Minimize expected regime-classification error with one, then two
    # independently prepared specimens. The second design precedes either readout.
    experiments=np.stack((1-likelihood,likelihood),axis=2)
    first=max(range(len(pairs)),key=lambda n:experiments[n].max(axis=0).sum())
    second=max(range(len(pairs)),key=lambda n:(experiments[first][:,:,None]*experiments[n][:,None,:]).max(axis=0).sum())
    return [pairs[first],pairs[second]]

def pay(prior,actual):
    out=np.zeros((8,2,8,8))
    for t,y,act,z in product(range(8),range(2),range(8),range(2)):
        mask=(TABLES[:,t]==y)&(TABLES[:,act]==z)
        votes=prior[mask]@TABLES[mask]
        guess=votes>prior[mask].sum()/2+1e-13
        out[t,y,act]+=actual[mask]@(TABLES[mask]==guess)
    return out

def route_scores(m):return (m[j,0,i]+m[j,1,k])/4
def build(models,physical,probes):
    def components(laws):
        sig=np.array([[law@parity(p) for p in probes] for law in laws])
        branches={}
        for x,y in product([0,1,None],repeat=2):
            weight=np.ones(2)/2
            for idx,bit in enumerate((x,y)):
                if bit is not None:weight*=sig[:,idx] if bit else 1-sig[:,idx]
            branches[x,y]=(weight.sum(),(weight@laws)/weight.sum())
        return branches
    fit,deploy=components(models),components(physical)
    data={}
    for b in fit:
        mass,q=fit[b];real,r=deploy[b]
        data[b]=dict(q=q,r=r,p=mass,t=real,fit=pay(q,q),test=pay(q,r))
    return data

def deviation_scores(rec,route):
    key=tuple(route)
    cache=rec.setdefault('deviations',{})
    if key not in cache:
        t,i,k=key
        obs=TABLES[:,t]
        cell=2*obs+np.where(obs,TABLES[:,k],TABLES[:,i])
        # Score every possible deviating route, decoding after both complete
        # transcripts. Unnormalized cell masses add to the total expected score.
        scores=sum(route_scores(pay(rec['q']*(cell==c),rec['q']*(cell==c))) for c in np.unique(cell))
        cache[key]=scores
    return cache[key]

def sequential(rec,sets,adverse=False):
    # Follower observes the first scientist's two reads before deciding.
    # Reuse cells across routes and all beneficiary allocations.
    cache=rec.setdefault('cells',{})
    fit=np.zeros((8,2,8,2));test=fit.copy()
    for j0,y,i0,z in product(range(8),range(2),range(8),range(2)):
        mask=(TABLES[:,j0]==y)&(TABLES[:,i0]==z)
        if not mask.any():continue
        key=mask.tobytes()
        if key not in cache:
            q=rec['q']*mask;r=rec['r']*mask
            cache[key]=(route_scores(pay(q,q)),route_scores(pay(q,r)))
        m,n=cache[key]
        b=m[:,sets[1]].sum(axis=1);a=m[:,sets[0]].sum(axis=1)
        # Follower breaks its own ties in the leader's favor.
        best=np.flatnonzero(b>=b.max()-1e-12)
        pick=best[a[best].argmin() if adverse else a[best].argmax()]
        fit[j0,y,i0]+=[a[pick],b[pick]]
        test[j0,y,i0]+=[n[pick,ids].sum() for ids in sets]
    options=fit[j,0,i]+fit[j,1,k]
    best=np.flatnonzero(options[:,0]>=options[:,0].max()-1e-12)
    pick=best[options[best,1].argmin() if adverse else options[best,1].argmax()]
    return options[pick],(test[j,0,i]+test[j,1,k])[pick],routes[pick].tolist()

def evaluate(data,sites):
    branches=list(product(range(2),repeat=2))
    sets=[list(sites),sorted(set(range(8))-set(sites))]
    solo=np.empty((2,2));observed=solo.copy()
    for s,z in product(range(2),repeat=2):
        rec=data[(z,None) if s==0 else (None,z)]
        score=route_scores(rec['fit']).take(sets[s],axis=-1).sum(axis=-1)
        pick=score.argmax()
        solo[s,z]=score[pick]
        observed[s,z]=route_scores(rec['test'])[pick,sets[s]].sum()
    branch_data=[]
    for b in branches:
        rec=data[b]
        m,n=rec['fit'],rec['test']
        a=m[:,:,:,sets[0]].sum(axis=3)
        mask=(a[j,0,i]>=a[j,0].max(axis=1)-1e-12)&(a[j,1,k]>=a[j,1].max(axis=1)-1e-12)
        branch_data.append((np.stack([route_scores(m)[:,ids].sum(axis=1) for ids in sets]),
                            np.stack([route_scores(n)[:,ids].sum(axis=1) for ids in sets]),mask))
    def solve(free=False):
        # Remove dominated scores in each branch before solving for lotteries.
        blocks=[];variables=[]
        for b,(scores,test,mask) in enumerate(branch_data):
            order=sorted((n for n in range(len(routes)) if not free or mask[n]),key=lambda n:(-scores[0,n],-scores[1,n],n))
            top=-1
            for n in order:
                if scores[1,n]>top+1e-12:
                    blocks.append((b,n));variables.append(scores[:,n]);top=scores[1,n]
        M=len(blocks)
        eq=np.zeros((4,M+1));A=np.zeros((4,M+1));A[:,-1]=1
        for col,(idx,n) in enumerate(blocks):
            b=branches[idx];eq[idx,col]=1
            for s,z in enumerate(b):
                info=(z,None) if s==0 else (None,z)
                A[2*s+z,col]=-data[b]['p']/data[info]['p']*variables[col][s]
        sol=linprog([0]*M+[-1],A_ub=A,b_ub=-solo.ravel(),A_eq=eq,b_eq=np.ones(4),
                    bounds=[(0,None)]*M+[(None,None)],method='highs')
        assert sol.success
        result=np.zeros((2,2));checks=result.copy();policy=[]
        for w,(idx,n) in zip(sol.x,blocks):
            if w<1e-11:continue
            b=branches[idx];policy.append([idx,int(n),float(w)])
            for s,z in enumerate(b):
                info=(z,None) if s==0 else (None,z)
                checks[s,z]+=w*data[b]['p']/data[info]['p']*branch_data[idx][0][s,n]
                result[s,z]+=w*data[b]['t']/data[info]['t']*branch_data[idx][1][s,n]
        assert abs((checks-solo).min()-sol.x[-1])<1e-8
        # Dual probability weights on interim constraints bound *every* route,
        # including those pruned before optimization.
        dual=-sol.ineqlin.marginals.reshape(2,2)
        upper=-(dual*solo).sum()
        for idx,b in enumerate(branches):
            scores,_,mask=branch_data[idx]
            objective=sum(dual[s,z]*data[b]['p']/data[(z,None) if s==0 else (None,z)]['p']*scores[s] for s,z in enumerate(b))
            upper+=max(objective[mask] if free else objective)
        assert abs(upper-sol.x[-1])<1e-8
        return dict(margin=sol.x[-1],deployment=(result-observed).tolist(),policy=policy)
    gains=np.zeros((2,2));real=gains.copy()
    for idx,b in enumerate(branches):
        scores,test,_=branch_data[idx]
        for s,z in enumerate(b):
            info=(z,None) if s==0 else (None,z)
            best=scores[s].argmax()
            gains[s,z]+=data[b]['p']/data[info]['p']*scores[s,best]
            real[s,z]+=data[b]['t']/data[info]['t']*test[s,best]
    assert np.min(gains-solo)>-1e-10
    # Preserve both two-read instruments. Each investigator pursues its own
    # four targets and sends the raw readings after its experiment.
    collaboration=np.zeros((2,2));deployed=collaboration.copy();cost=[];deviations=[]
    for idx,b in enumerate(branches):
        scores,_,_=branch_data[idx]
        picks=[routes[scores[s].argmax()] for s in range(2)]
        cells=np.zeros(256,dtype=int);read_sets=[set() for _ in range(256)]
        for first,after0,after1 in picks:
            y=TABLES[:,first]
            second=np.where(y,after1,after0)
            z=TABLES[np.arange(256),second]
            cells=4*cells+2*y+z
            for w in range(256):read_sets[w].update((int(first),int(second[w])))
        rec=data[b];F=np.zeros(2);T=np.zeros(2)
        for cell in np.unique(cells):
            m=cells==cell
            guesses=rec['q'][m]@TABLES[m]>rec['q'][m].sum()/2+1e-13
            for s,ids in enumerate(sets):
                right=(TABLES[m][:,ids]==guesses[ids]).sum(axis=1)/4
                F[s]+=rec['q'][m]@right;T[s]+=rec['r'][m]@right
        for s,z in enumerate(b):
            info=(z,None) if s==0 else (None,z)
            collaboration[s,z]+=rec['p']/data[info]['p']*F[s]
            deployed[s,z]+=rec['t']/data[info]['t']*T[s]
        tempt=[]
        for s in range(2):
            alternatives=deviation_scores(rec,picks[1-s])[:,sets[s]].sum(axis=1)
            original=scores[s].argmax()
            assert abs(alternatives[original]-F[s])<1e-10
            tempt.append(float(max(alternatives)-F[s]))
        deviations.append(tempt)
        cost.append(float(rec['r']@np.array([len(x) for x in read_sets])))
    assert np.min(collaboration-gains)>-1e-10
    seq=np.zeros((2,2));seq_test=seq.copy();conservative=seq.copy();conservative_test=seq.copy();leaders=[]
    for b in branches:
        rec=data[b]
        values,actual,lead=sequential(rec,sets)
        worst,wtest,_=sequential(rec,sets,adverse=True)
        leaders.append(lead)
        for s,z in enumerate(b):
            info=(z,None) if s==0 else (None,z)
            conservative[s,z]+=rec['p']/data[info]['p']*worst[s]
            conservative_test[s,z]+=rec['t']/data[info]['t']*wtest[s]
            seq[s,z]+=rec['p']/data[info]['p']*values[s]
            seq_test[s,z]+=rec['t']/data[info]['t']*actual[s]
    return dict(sites=sites,adverse=(conservative-solo).tolist(),adverse_deployment=(conservative_test-observed).tolist(),sequential=(seq-solo).tolist(),sequential_deployment=(seq_test-observed).tolist(),leaders=leaders,parallel=(collaboration-solo).tolist(),parallel_deployment=(deployed-observed).tolist(),deviations=deviations,distinct_sites=cost,shared=solve(),override=solve(True),exchange=(gains-solo).tolist(),exchange_deployment=(real-observed).tolist())
def run():
    models=np.array([prob(calibrated(n,17001+n)) for n in range(2)])
    physical=np.array([prob(truth(t)) for t in [[170,204,170&204,240],[240,170&240,204&240,204]]])
    probes=calibration(models)
    data=build(models,physical,probes)
    return dict(probes=probes,signal_masses={str(b):[r['p'],r['t']] for b,r in data.items()},rows=[evaluate(data,s) for s in combinations(range(8),4)])
if __name__=='__main__':
    (HERE/'results.json').write_text(json.dumps(run()))
