"""Infer a changed channel order from unlabeled readings; compare identical founder options."""
from itertools import combinations
import json
from pathlib import Path

import numpy as np
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from acquisition import design,fit

def audit(record):
    data=load_digits()
    seed=record['seed']
    old,new=train_test_split(np.arange(len(data.target)),test_size=497,random_state=seed,stratify=data.target)
    x=design(data.images/16,record['results']['steward']['partition'])[:,1:]
    targets=np.column_stack((np.eye(10)[data.target],data.images.reshape(-1,64)/16))
    mean=x[old].mean(0)
    precision=np.linalg.inv(np.cov(x[old].T)+.001*np.eye(8))
    add=lambda v:np.column_stack((np.ones(len(v)),v))
    coef=fit(add(x[old]),targets[old])
    orders=[np.arange(8)]
    for i,j in combinations(range(8),2):
        p=np.arange(8);p[i],p[j]=p[j],p[i];orders.append(p)
    orders=np.array(orders)
    test=new[32:]
    out={}
    for count in (0,1,8,32):
        correct=0;loss=[]
        for true_order in orders:
            raw=x[new[:count]][:,true_order]
            if count:
                centered=raw[:,orders]-mean
                energies=np.einsum('nki,ij,nkj->k',centered,precision,centered)
                chosen=orders[np.argmin(energies)]
            else:
                chosen=orders[0]
            correct+=int(np.array_equal(chosen,true_order))
            restored=x[test][:,true_order][:,chosen]
            errors=(add(restored)@coef-targets[test])**2
            loss.append([errors[:,:10].mean(),errors[:,10:].mean()])
        out[count]=dict(correct=correct,total=len(orders),loss=np.mean(loss,axis=0).tolist())
    return out

if __name__=='__main__':
    print(json.dumps([audit(r) for r in json.loads(Path('results.json').read_text())],indent=2))
