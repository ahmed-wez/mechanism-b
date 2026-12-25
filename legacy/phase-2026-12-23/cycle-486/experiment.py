"""Objective-specific reconstruction from matched auxiliary records, without shared test labels."""
import json
from pathlib import Path

import numpy as np
from sklearn.datasets import load_digits

HERE=Path(__file__).resolve().parent
digits=load_digits()
features=digits.images.reshape(-1,4,2,4,2).mean(axis=(2,4)).reshape(-1,16)
sets=[features[digits.target==j] for j in range(10)]
p=16
nx,ny=4,8
a=nx/(nx+ny)
b=1-a

def fit_metric(classes):
    residuals=np.concatenate([sets[j]-sets[j].mean(axis=0) for j in classes])
    cov=residuals.T@residuals/(len(residuals)-len(classes))
    return cov

def trials(classes,seed,count=512):
    gen=np.random.default_rng(seed)
    for match in (True,False):
        for i in classes:
            for j in classes:
                if (i==j)!=match:continue
                # Enterprise asks for template i; the beneficiary asks for template j.
                x=sets[i][gen.integers(len(sets[i]),size=(count,12))]
                y=sets[j][gen.integers(len(sets[j]),size=(count,12))]
                yield match,x,y,sets[i].mean(axis=0),sets[j].mean(axis=0)

def estimates(x,y,metric):
    X=x[:,:nx].mean(1)
    Y=y[:,:ny].mean(1)
    D=X-Y
    W=np.linalg.inv(metric)
    norm=np.einsum('bi,ij,bj->b',D,W,D)
    # Estimate the common scalar variance after transformation from within-batch residuals.
    resid=np.concatenate([x[:,:nx]-X[:,None],y[:,:ny]-Y[:,None]],axis=1)
    m=(nx+ny-2)*p
    variance=np.einsum('bti,ij,btj->b',resid,W,resid)/m*(1/nx+1/ny)
    shrink=(p-2)/(1+2/m)*variance/np.maximum(norm,1e-12)
    # Positive part avoids reversing the sign of a nearly indistinguishable contrast.
    gain=np.maximum(0.,1-shrink)[:,None]
    U=a*X+b*Y
    return {'X':X,'Y':Y,'pooled':U,'private':U+b*gain*D,'human':U-a*gain*D,
            'all_X':x.mean(1),'all_Y':y.mean(1)}

def assess(classes,seed,metric):
    out={True:{},False:{}}
    for match,x,y,theta,eta in trials(classes,seed):
        for name,z in estimates(x,y,metric).items():
            mse=[np.mean((z-theta)**2),np.mean((z-eta)**2)]
            out[match].setdefault(name,[]).append(mse)
    return {str(k):{name:np.mean(v,axis=0).tolist() for name,v in group.items()} for k,group in out.items()}

train=list(range(4))
valid=[4,5]
cov=fit_metric(train)
candidates={'identity':np.eye(p),'diagonal':np.diag(np.diag(cov))+.1*np.eye(p),
            'full':cov+.1*np.eye(p)}
validation={name:assess(valid,4860,M) for name,M in candidates.items()}
def loss(summary,name,index):
    return sum(group[name][index] for group in summary.values())/2
choices={name:min(candidates,key=lambda k:loss(validation[k],name,index))
         for name,index in [('private',0),('human',1)]}
payload={name:dict(method=k,metric=candidates[k].tolist()) for name,k in choices.items()}
(HERE/'successor.json').write_text(json.dumps(payload,indent=2))
policies=json.loads((HERE/'successor.json').read_text())
test={name:assess([6,7,8,9],4861,np.array(child['metric'])) for name,child in policies.items()}
# Stronger private family also has a fitted constant pool weight, learned on validation.
num=den=0.
for match,x,y,theta,eta in trials(valid,4860):
    X=x[:,:nx].mean(1)
    D=y[:,:ny].mean(1)-X
    num+=np.mean((theta-X)*D)
    den+=np.mean(D**2)
weight=float(np.clip(num/den,0,1))
mix={True:[],False:[]}
for match,x,y,theta,eta in trials([6,7,8,9],4861):
    z=(1-weight)*x[:,:nx].mean(1)+weight*y[:,:ny].mean(1)
    mix[match].append([np.mean((z-theta)**2),np.mean((z-eta)**2)])
output=dict(choices=choices,validation=validation,test=test,weight=weight,
            fixed={str(k):np.mean(v,axis=0).tolist() for k,v in mix.items()})
(HERE/'results.json').write_text(json.dumps(output,indent=2))
print(choices,weight)
for name,decoder in [('X','private'),('Y','human'),('private','private'),('human','human'),('all_X','private'),('all_Y','human'),('pooled','private')]:
    print(name,[test[decoder][s][name] for s in ('True','False')])
print(output['fixed'])
