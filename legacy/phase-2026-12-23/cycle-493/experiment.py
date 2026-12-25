from fractions import Fraction as F
from pathlib import Path
import json,sys
import numpy as np
from sklearn.datasets import load_iris
from compile import compile_menu
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'cycle-492'))
from study import mass

def encode(x):
    if isinstance(x,F):return str(x)
    raise TypeError(str(type(x)))

def iris():
    data=load_iris().data
    train,test=np.split(np.random.default_rng(492).permutation(len(data)),[90])
    from itertools import combinations
    results=[]
    for target in range(4):
        y=(data[:,target]>np.median(data[train,target])).astype(int)
        for aa,bb in combinations([j for j in range(4) if j!=target],2):
            z=[np.digitize(data[:,j],np.quantile(data[train,j],[1/3,2/3])) for j in (aa,bb)]
            x=3*z[0]+z[1]
            table=np.ones((9,2),int)
            np.add.at(table,(x[train],y[train]),1)
            rows=[[F(int(n)) for n in row] for row in table]
            a,b=F(1,5),F(3,4)
            k,atoms,r=compile_menu(rows,a,b)
            probs=[t/sum((f,t)) for f,t in rows]
            fitted=json.loads(json.dumps(dict(mix=k,raw=probs),default=encode))
            metrics={}
            for mode in ['raw','compiled']:
                tp=fp=loss=F(0)
                for i in test:
                    j=x[i];q=F(fitted['raw'][j])
                    pooled=F(fitted['mix'][j]) if mode=='compiled' else F(0)
                    for weight,p in [(pooled,b),(1-pooled,q)]:
                        tp+=weight*int(y[i])*(p>=b)
                        fp+=weight*(1-int(y[i]))*(p>=b)
                        loss+=weight*(p-int(y[i]))**2
                metrics[mode]=dict(private=tp-fp/4,human=tp-3*fp,tp=tp,fp=fp,brier=loss/len(test))
            results.append(dict(target=target,sensors=[aa,bb],rows=rows,fitted=fitted,stats=r,test=metrics))
    return results

if __name__=='__main__':
    results=iris()
    k,atoms,r=compile_menu(mass,F(1,5),F(3,4))
    report=dict(fixture=dict(kernel=k,atoms=atoms,stats=r),transfer=results)
    (HERE/'results.json').write_text(json.dumps(report,default=encode,indent=2))
    print(r)
    for key in ['private','human','brier']:
        dif=[v['test']['compiled'][key]-v['test']['raw'][key] for v in results]
        print(key,float(sum(dif)),[sum(v>0 for v in dif),sum(v==0 for v in dif),sum(v<0 for v in dif)])
    print('feasible',sum(v['stats']['feasible'] for v in results),'pooling',sum(v['stats']['pooled_mass']>0 for v in results))
