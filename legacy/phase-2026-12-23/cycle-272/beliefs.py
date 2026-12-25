"""Can another subjective belief explain an unfettered private scientist's choices?"""
import sys,json,math
from pathlib import Path
from fractions import Fraction
import numpy as np
from scipy.optimize import linprog
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'cycle-271'))
import new_channel as lab

def audit(blocks,channels,reference):
    # A witness is an unconditional alternative plan for a single forced
    # first-probe transcript. Compare private correct predictions world by world.
    cuts={}
    labels={}
    p=reference.copy()
    for iteration in range(260):
        fresh=[]
        for j,y,sites,action,realized in blocks:
            mask=channels[j]==y
            marginal=p*mask
            for i,ch in enumerate(channels):
                forecasts=[]
                for z in (0,1):
                    m=marginal*(ch==z)
                    forecasts.append(2*(m@lab.TABLES[:,sites])>m.sum())
                pred=np.asarray(forecasts)[ch]
                gain=mask*((lab.TABLES[:,sites]==pred).sum(axis=1)-realized)
                if gain@p>2e-8:
                    key=gain.astype(np.int8).tobytes()
                    if key not in cuts:
                        cuts[key]=gain
                        labels[key]=[j,y,int(action),i,[d.astype(int).tolist() for d in forecasts]]
                        fresh.append(key)
        if not fresh:
            positive=p[p>1e-10].min()
            ratios=[Fraction(float(v/positive)).limit_denominator(100000) for v in p]
            den=math.lcm(*(r.denominator for r in ratios))
            masses=[int(r*den) for r in ratios]
            # Independent integer replay by counting correct site predictions
            # inside each observation cell, without reusing the separation code.
            w=np.array(masses,dtype=object)
            for j,y,sites,act,realized in blocks:
                obs=channels[j]==y
                chosen=sum(w[obs]*realized[obs])
                for channel in channels:
                    best=0
                    for z in (0,1):
                        cell=obs & (channel==z)
                        for site in sites:
                            best+=max(sum(w[cell & (lab.TABLES[:,site]==b)]) for b in (0,1))
                    assert chosen>=best
            cert={}
            if min(w[reference>0])==0:
                dual=-opt.ineqlin.marginals[:len(cuts)]
                scaled=dual/max(dual)
                terms=[(Fraction(float(c)).limit_denominator(100000),g)
                       for c,g in zip(scaled,cuts.values()) if c>1e-10]
                den=math.lcm(*(c.denominator for c,g in terms))
                gain=sum(int(c*den)*g.astype(object) for c,g in terms)
                assert min(gain)>=0 and max(gain)>0
                cert=dict(excluded_worlds=np.flatnonzero(gain>0).tolist(),
                          certificate=[(int(c*den),labels[g.astype(np.int8).tobytes()],g.tolist()) for c,g in terms])
            return dict(floor=float(min(p[reference>0]/reference[reference>0])),rounds=iteration,cuts=len(cuts),
                        integer_witness=masses,**cert)
        # q(w) >= t * reference(w). Maximize t; all 256 worlds have support.
        A=np.vstack((np.column_stack((list(cuts.values()),np.zeros(len(cuts)))),
                     np.column_stack((-np.eye(256),reference))))
        opt=linprog([0]*256+[-1],A_ub=A,b_ub=np.zeros(len(A)),A_eq=[[1]*256+[0]],b_eq=[1],
                    bounds=(0,None),method='highs')
        if opt.status==2:
            return dict(floor=None,rounds=iteration+1,cuts=len(cuts))
        assert opt.success,opt.message
        p=np.maximum(0,opt.x[:-1])
    raise RuntimeError('constraint-generation limit')

def run():
    a=lab.Scientist()
    for phase in (0,1):
        lab.commission(a,phase,17001+phase)
        a,_=a.build()
    prior=lab.weights(a); ref=prior/prior.sum()
    channels=np.vstack([lab.TABLES.T,lab.responses[56]]).astype(int)
    fit,_=lab.extended(prior,prior,channels[-1],lab.tables(prior,prior))
    rows=json.loads((HERE.parent/'cycle-269/results.json').read_text())['runs']['successor']['rows']
    result=[]
    for r in rows:
        sites=r['subset']; u=lab.utilities(fit,sites)
        h=Fraction(r['winner']['h'])
        tree=lab.policy(u,h)
        if all(u[0,j,y,tree[j,y]]==u[0,j,y].max() for j,y in np.ndindex(8,2)):
            result.append(dict(sites=sites,h=str(h),floor=1,control=True))
            continue
        blocks=[]
        for j,y in np.ndindex(8,2):
            action=tree[j,y];ch=channels[action]
            dec=[]
            for z in (0,1):
                m=prior*((channels[j]==y)&(ch==z))
                dec.append(2*(m@lab.TABLES[:,sites])>m.sum())
            realized=(lab.TABLES[:,sites]==np.asarray(dec)[ch]).sum(axis=1)
            blocks.append((j,y,sites,action,realized))
        record=dict(sites=sites,h=str(h),**audit(blocks,channels,ref))
        if record['floor']==0:
            deployment=lab.exact_physical_weights()
            record['deployment_support']=audit(blocks,channels,(deployment>0)/sum(deployment>0))
        result.append(record)
    return result
if __name__=='__main__':
    (HERE/'results.json').write_text(json.dumps(run()))
