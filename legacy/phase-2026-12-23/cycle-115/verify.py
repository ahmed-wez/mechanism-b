"""Independent integer mask readout and SVD ridge refit for every published split."""
import json
import numpy as np
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split

data=load_digits()
worst=0
for row in json.load(open('results.json')):
    ids,held=train_test_split(np.arange(len(data.target)),test_size=497,
                              random_state=row['seed'],stratify=data.target)
    pixels=data.data/16
    target=np.column_stack((np.eye(10)[data.target],pixels))
    for name,record in row['results'].items():
        boxes=record['partition']
        masks=np.zeros((len(boxes),8,8))
        for mask,(r,s,c,d) in zip(masks,boxes):
            mask[r:s,c:d]=1
        assert np.all(masks.sum(axis=0)==1)
        bank=masks.reshape(len(boxes),64).T
        features=(pixels@bank)/np.sqrt(bank.sum(axis=0))
        centered=features-features[ids].mean(axis=0)
        ybar=target[ids].mean(axis=0)
        u,s,v=np.linalg.svd(centered[ids],full_matrices=False)
        prediction=(centered[held]@v.T*(s/(s*s+.05)))@(u.T@(target[ids]-ybar))+ybar
        err=(prediction-target[held])**2
        for observed,expected in ((err[:,:10].mean(),record['class_mse']),
                                  (err[:,10:].mean(),record['reconstruction_mse']),
                                  (err[:,10+row['selected_pixel']].mean(),record['new_pixel_mse'])):
            worst=max(worst,abs(expected-observed))
assert worst<1e-10
print(json.dumps({'independent_partition_and_loss_checks':25,'max_loss_difference':worst}))
