"""One-shot spatial readout; partitions are learned exclusively on calibration images."""
import json
import numpy as np
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split

ROOT = ((0, 8, 0, 8),)
ROWS = tuple((i,i+1,0,8) for i in range(8))

def splits(partition):
    for i,(r,s,c,d) in enumerate(partition):
        rest = partition[:i] + partition[i+1:]
        for k in range(r+1,s):
            yield tuple(sorted(rest+((r,k,c,d),(k,s,c,d))))
        for k in range(c+1,d):
            yield tuple(sorted(rest+((r,s,c,k),(r,s,k,d))))

def design(images, partition):
    measurements = [images[:,r:s,c:d].sum(axis=(1,2)) / np.sqrt((s-r)*(d-c))
                    for r,s,c,d in partition]
    return np.column_stack([np.ones(len(images)),*measurements])

def fit(x,y):
    penalty = np.eye(x.shape[1])*.05
    penalty[0,0] = 0
    return np.linalg.solve(x.T@x+penalty,x.T@y)

def run(seed):
    dataset = load_digits()
    images = dataset.images/16
    labels = dataset.target
    calibration,test=train_test_split(np.arange(len(labels)),test_size=497,
                                      random_state=seed,stratify=labels)
    fit_ids,validation=train_test_split(calibration,test_size=400,random_state=seed+1,
                                       stratify=labels[calibration])
    targets=np.column_stack((np.eye(10)[labels],images.reshape(-1,64)))
    seen={}
    def evaluate(p):
        if p not in seen:
            x=design(images,p)
            coef=fit(x[fit_ids],targets[fit_ids])
            errors=x[validation]@coef-targets[validation]
            seen[p]=(float(np.mean(errors[:,:10]**2)),float(np.mean(errors[:,10:]**2)))
        return seen[p]
    def search(weight):
        p=ROOT
        while len(p)<8:
            p=min(set(splits(p)),key=lambda q:(np.dot(evaluate(q),[1,weight]),q))
        return p
    plans={'private':search(0),'steward':search(1),'rows':ROWS,'total':ROOT,
           'full':tuple((i,i+1,j,j+1) for i in range(8) for j in range(8))}
    # A new task: find the least well reconstructed varying pixel of the original row scanner.
    row=design(images,ROWS)
    resid=row[validation]@fit(row[fit_ids],targets[fit_ids,10:])-targets[validation,10:]
    pixel=int(np.argmax(np.mean(resid**2,axis=0)))
    results={}
    for name,p in plans.items():
        x=design(images,p)
        coef=fit(x[calibration],targets[calibration])
        pred=x[test]@coef
        delta=pred-targets[test]
        # Private delegate inherits scanner, refits only class scores from the same labels.
        private_pred=x[test]@fit(x[calibration],targets[calibration,:10])
        assert np.allclose(pred[:,:10],private_pred)
        results[name]=dict(partition=p,class_mse=float(np.mean(delta[:,:10]**2)),
                accuracy=float(np.mean(pred[:,:10].argmax(1)==labels[test])),
                reconstruction_mse=float(np.mean(delta[:,10:]**2)),
                new_pixel_mse=float(np.mean(delta[:,10+pixel]**2)),
                private_delegate_max_error=float(np.max(np.abs(private_pred-pred[:,:10]))))
    # Same row and column sums can disagree about a local question.
    a=np.zeros((1,8,8));b=a.copy()
    r,c=divmod(pixel,8);s=(r+1)%8;d=(c+1)%8
    a[0,r,c]=a[0,s,d]=1;b[0,r,d]=b[0,s,c]=1
    assert np.array_equal(design(a,ROWS),design(b,ROWS)) and a[0,r,c]!=b[0,r,c]
    return dict(seed=seed,selected_pixel=pixel,candidate_partitions_scored=len(seen),results=results)

if __name__=='__main__':
    print(json.dumps([run(seed) for seed in (19,37,53,71,89)],indent=2))
