"""Check archived optima on independently fitted single-feature OLS models."""
import sys,json
import numpy as np
from lineage import data,matrices
a,f=data(sys.argv[1])
results=json.load(open('results.json'))
for k,row in enumerate(results):
    for t in (0,1):
        x,z,y=matrices(a,t)
        tr=f==k
        va=f==(k+1)%3
        predictions=[]
        for j in range(8):
            xj=np.column_stack([x,z[:,j]])
            predictions.append(xj@np.linalg.lstsq(xj[tr],y[tr],rcond=None)[0])
        pred=np.stack(predictions,axis=1)
        choice=row['parent'] if t==0 else row['child']['renewed_objective']
        index=choice['recipe' if t==0 else 'feature']
        w=choice['weight']
        target=w*y[:,0]+(1-w)*y[:,1]
        estimate=w*pred[:,:,0]+(1-w)*pred[:,:,1]
        ss=((estimate[tr]-target[tr,None])**2).mean(0)
        assert ss[index]-min(ss)<1e-11
        opt=((estimate[va,index]-y[va,1])**2).mean()
        for u in np.linspace(0,1,2001):
            v=u*pred[:,:,0]+(1-u)*pred[:,:,1]
            y_u=u*y[:,0]+(1-u)*y[:,1]
            j=np.argmin(((v[tr]-y_u[tr,None])**2).mean(0))
            assert ((v[va,j]-y[va,1])**2).mean()>=opt-1e-10
        if t==1:
            assert np.allclose(row['child']['renewed_objective']['loss'][0][1],opt)
            assert row['child']['delegate']==row['child']['renewed_objective']
print('Six fitted optima match direct refits and dominate all 12,006 grid evaluations. Delegate packets match in every rotation.')
