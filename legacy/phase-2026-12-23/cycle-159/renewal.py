"""A successor learns whether to keep its predecessor's acquisition rule after peer revisions."""
from pathlib import Path
import json,sys
import numpy as np
import pandas as pd
from scientist import dataset

def policies(bits,values,head):
    n,d=bits.shape; a=values.shape[1]
    pos=(bits.T.astype(float)@values)
    total=values.sum(0)
    sums=np.stack([total-pos,pos],axis=1)
    acts=sums.argmax(2)
    cnt=np.stack([(~bits).sum(0),bits.sum(0)],axis=1)
    acts[cnt==0]=total.argmax()
    selected=sums.max(2).sum(1).argmax()
    return [(int(selected),acts[selected]),(-1,np.repeat(total.argmax(),2))]

def take(spec,bits):
    q,action=spec
    return action[bits[:,q].astype(int)] if q>=0 else np.repeat(action[0],len(bits))

def main():
    df=pd.read_csv(sys.argv[1] if len(sys.argv)>1 else '/private/tmp/t2154-individual_data.csv')
    rows=[]
    for cond,step in [('del3',2),('del5',1)]:
        bits,y,g=dataset(df[df.condition==cond],step)
        folds=np.array_split(np.random.default_rng(159).permutation(np.unique(g)),5)
        for j,test in enumerate(folds):
            valid=np.isin(g,folds[(j+1)%5])
            final=np.isin(g,test); train=~(valid|final)
            for head in (0,1):
                source=policies(bits[0][train],y[0][train,:,head],head)
                rebuilt=policies(bits[1][train],y[1][train,:,head],head)
                portfolio=source+rebuilt
                scores=[y[1][valid][np.arange(valid.sum()),take(p,bits[1][valid]),head].mean() for p in portfolio]
                # Prefer a cheaper policy for equal validation value.
                pick=max(range(4),key=lambda i:(scores[i],portfolio[i][0]<0,-i))
                for i,p in enumerate(portfolio+[portfolio[pick]]):
                    a=take(p,bits[1][final]); actual=y[1][final][np.arange(final.sum()),a,:]
                    # Portable handoff; independently interpret the saved specification on fresh cases.
                    child=json.loads(json.dumps([p[0],p[1].tolist()]))
                    cross=np.array([child[1][int(row[child[0]]) if child[0]>=0 else 0] for row in bits[1][final]])
                    assert np.array_equal(cross,a)
                    for val in actual: rows.append((head,i,int(p[0]>=0),*val))
    out=pd.DataFrame(rows,columns=['head','policy','queries','owner','peers','success']).groupby(['head','policy']).mean()
    Path('renewal.json').write_text(out.reset_index().to_json(orient='records',indent=2))
    print(out.round(3))
if __name__=='__main__': main()
