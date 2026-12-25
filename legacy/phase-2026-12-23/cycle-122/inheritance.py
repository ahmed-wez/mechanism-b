"""Matched learned scientists and exact finite observation trees for inheritance by posterior sampling."""
import json,sys
from pathlib import Path
import numpy as np
import torch
old=Path(__file__).resolve().parents[1]/'cycle-114'
sys.path.insert(0,str(old))
from mixed import Agent,sample,track,boot,invert,design_estimate

def reconstruct():
    base=Agent();base.clockless=True
    base.load_state_dict(torch.load(old/'clockless_human_parent.pt',weights_only=True))
    out=[]
    for w in (1,0):
        child=boot(base);opt=torch.optim.Adam(child.parameters(),lr=.012)
        for step in range(64):
            z=sample(123000+step,64);u,t,_,probes,_,_=track(child,z)
            with torch.no_grad():teacher=track(base,z)[3]
            loss=((u-t).square()+w*(u-z[5]).square()).mean()+.4*(probes-teacher).square().mean()
            opt.zero_grad();loss.backward();opt.step()
        out.append(child)
    return out

@torch.no_grad()
def observe(nets,seed,n,shift):
    probs=[];rates=[];loss=[]
    for site,(a,m) in enumerate([(-.18,-.48),(-.18,.48),(.18,-.48),(.18,.48),(0.,0.)]):
        z=sample(seed+site,n,shift)
        z[0]=z[0]*.55+a;z[5]=z[5]*.45+m
        if shift=='reference_shift':z[5]=-z[5]
        fixed=design_estimate(z)[0]
        ps=[];wins=[];ls=[]
        for net in nets:
            u,t,_,xs,ys,_=track(net,z);estimated=invert(xs,ys,z[4])[0]
            ps.append(float((u>0).double().mean()))
            wins.append([float(((u-t).abs()<t.abs()).double().mean()),
                         float(((estimated-t).abs()<(fixed-t).abs()).double().mean())])
            ls.append([float((u-t).square().mean()),float((u-z[5]).square().mean())])
        probs.append(ps);rates.append(wins);loss.append(ls)
    return np.array(probs),np.mean(rates,axis=0),np.mean(loss,axis=0)

def posterior(x):
    return x/x.sum() if x.sum()>0 else np.array([.5,.5])

def impurity(p):
    return 2*p[0]*p[1]

def leaves(model,actual,depth,method,prior):
    pieces=[]
    def walk(belief,mass,left,path):
        if not left:
            pieces.append((mass,belief,path));return
        risks=[sum((belief*z).sum()*impurity(posterior(belief*z)) for z in [v,1-v]) for v in model]
        site=int(np.argmin(risks)) if method=='active' else 0
        for bit in (0,1):
            l=model[site] if bit else 1-model[site]
            g=actual[site] if bit else 1-actual[site]
            walk(posterior(belief*l),mass*g,left-1,path+[(site,bit)])
    walk(prior,np.ones(2),depth,[])
    return pieces

def measures(pieces,prior):
    m=sum(np.outer(mass,belief) for mass,belief,_ in pieces)
    assert np.allclose(m.sum(1),1)
    hp,ph=m[0,1],m[1,0];share=ph/(hp+ph) if hp+ph>0 else None
    return dict(kernel=m.tolist(),human_share_limit=share,
                human_from_all_private_generation_5=float(np.linalg.matrix_power(m,5)[1,0]),
                generation_50=float(np.linalg.matrix_power(m,50)[1,0]),
                flux_gap=float(prior[0]*hp-prior[1]*ph),
                sites_by_depth=[sorted({p[j][0] for _,_,p in pieces}) for j in range(len(pieces[0][2]))])

def births(pieces,prior,r):
    # Reference quality test independent of the transcript given parent type.
    M=np.zeros((2,2))
    for law,_,_ in pieces:
        mass=law*r
        if np.any(mass):
            M+=np.outer(mass,posterior(prior*mass))
    w,v=np.linalg.eig(M.T)
    i=np.argmax(w);vec=v[:,i].real;vec/=vec.sum()
    assert np.allclose(M.sum(1),r)
    return dict(mean_offspring=r.tolist(),M=M.tolist(),human_fraction_of_mean_limit=float(vec[0]),
                growth=float(w[i].real),balance_error=float(abs(prior[0]*M[0,1]-prior[1]*M[1,0])))

def main():
    nets=reconstruct()
    cal,_,_=observe(nets,121250,128,False)
    # Smooth fitted likelihoods to avoid assigning zero probability to finite-sample surprises.
    fit=(128*cal+1)/130
    base,rates,loss=observe(nets,120000,2048,False)
    curved,_,_=observe(nets,121000,2048,True)
    flip,_,_=observe(nets,121000,2048,'reference_shift')
    prior=np.array([.5,.5]);res={}
    for n in (1,3,6):
        for method in ('fixed','active'):
            for name,model,actual in [('matched',base,base),('limited_calibration',fit,base),
                             ('new_curves',fit,curved),('reversed_reference',fit,flip),
                             ('recalibrated_reference',flip,flip)]:
                traces=leaves(model,actual,n,method,prior)
                res[f'{n}_{method}_{name}']=measures(traces,prior)
    traces=leaves(base,base,3,'active',prior)
    return dict(prior=prior.tolist(),probabilities={'fit':fit.tolist(),'base':base.tolist(),
                'curved':curved.tolist(),'reversed':flip.tolist()},losses=loss.tolist(),
                runs=res,selection={k:births(traces,prior,1+rates[:,i]) for i,k in enumerate(['production','science'])})
if __name__=='__main__':print(json.dumps(main(),indent=2))
