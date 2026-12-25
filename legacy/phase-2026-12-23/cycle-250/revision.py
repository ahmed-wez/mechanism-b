"""Transfer a learned summary selector to a new domain and change its decision criterion."""
from pathlib import Path
from collections import defaultdict
import hashlib
import json
import re
import sys
import numpy as np
from sklearn.linear_model import Ridge

def read(path):
    arms=['sup4_6b_ppo_rm4_6b','sup4_6b','lead2' if 'tldr' in path.name else 'lead3']
    grouped=defaultdict(lambda:defaultdict(list))
    for line in path.open():
        r=json.loads(line);s=r['summary']
        if s['policy'] not in arms:continue
        info=r['info'];source=info.get('post',info.get('article'))
        assert source
        tokenize=lambda t:re.findall(r"[a-z0-9']+",t.lower())
        src=tokenize(source);ts=tokenize(s['text']);vocab=set(src)
        n=max(1,len(ts));j=arms.index(s['policy'])
        features=[float(i==j) for i in range(3)]+[np.log1p(len(src)),np.log1p(n),
                    len(set(ts))/n,sum(t in vocab for t in ts)/n,
                    len(set(zip(ts,ts[1:])) & set(zip(src,src[1:])))/n]
        axes=s['axes']
        if not all(axes.get(k) is not None for k in ['accuracy','coverage']):continue
        y=[int(axes['coverage'])>=5,int(axes['accuracy'])<5]
        key=(info['id'],r['worker'])
        grouped[key][j].append((features,y))
    panels=[]
    for (doc,_),options in grouped.items():
        if set(options)!={0,1,2} or any(len(v)!=1 for v in options.values()):continue
        x,y=zip(*(options[i][0] for i in range(3)))
        panels.append((doc,np.array(x),np.array(y,dtype=float)))
    return panels

def fit(panels):
    x=np.concatenate([x for _,x,_ in panels]);y=np.concatenate([y for _,_,y in panels])
    return Ridge(alpha=1).fit(x,y)

def experiment(source,target):
    base=fit(source)
    ids=sorted({r[0] for r in target},key=lambda s:hashlib.sha256(s.encode()).digest())
    calibration=set(ids[:32]);test=[p for p in target if p[0] not in calibration]
    design=[p for p in target if p[0] in calibration]
    # 32 target documents, one complete assessor panel per document.
    design=list({doc:(doc,x,y) for doc,x,y in design}.values())
    calibrator=fit(design)
    out=defaultdict(lambda:defaultdict(list))
    def add(name,doc,value):
        if len(value)==2:
            value=[*value,value[0]*(1-value[1])]
        out[name][doc].append(value)
    opposite=0;panels=0
    for doc,x,y in test:
        panels+=1
        for i,name in enumerate(['ppo','supervised','extract']):add(name,doc,y[i])
        for method,model in [('transferred',base),('relearned',calibrator)]:
            pred=model.predict(x)
            private=int(pred[:,0].argmax());protect=int(pred[:,1].argmin())
            ext=min(range(3),key=lambda j:float(pred[j,1]))
            assert ext==protect
            add(method+'_coverage',doc,y[private]);add(method+'_accuracy',doc,y[protect])
            add(method+'_switch',doc,[int(private!=protect)])
        # An observed pair exhibits strict conflict at both thresholds.
        opposite+=any(all(y[i]-y[j]==[1,1]) for i in range(3) for j in range(3))
    means={k:np.mean([np.mean(v,axis=0) for v in docs.values()],axis=0).tolist()
           for k,docs in out.items()}
    # Retrospective upper envelope for randomizing independently of document.
    # Every optimum of this two-constraint LP uses at most two arms.
    from scipy.optimize import linprog
    fixed=np.array([means[k][:2] for k in ('ppo','supervised','extract')])
    mixtures={}
    for policy in ('transferred_accuracy','relearned_accuracy','relearned_coverage'):
        cov,risk=means[policy][:2]
        result=linprog(-fixed[:,0],A_ub=[fixed[:,1]],b_ub=[risk],A_eq=[[1,1,1]],b_eq=[1],bounds=(0,1))
        if result.success:
            vals=[c for c,r in fixed if r<=risk+1e-12]
            for c1,r1 in fixed:
                for c2,r2 in fixed:
                    if r1<risk<r2:
                        vals.append(c1+(c2-c1)*(risk-r1)/(r2-r1))
            assert np.isclose(max(vals),-result.fun)
            mixtures[policy]=dict(best_static=-result.fun,coverage_difference=cov+result.fun)
        else:mixtures[policy]=None
    return dict(static_frontier=mixtures,design_docs=len(design),test_docs=len(ids)-len(design),panels=panels,
                conflicts=opposite,methods=means)

if __name__=='__main__':
    folder=Path(sys.argv[1]);paths=[folder/f't2250-{b}.json' for b in ['tldraxis2','cnndm4']]
    reddit,news=map(read,paths)
    assert not {p[0] for p in reddit}&{p[0] for p in news}
    print(json.dumps(dict(digests={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in paths},
            reddit_to_news=experiment(reddit,news),news_to_reddit=experiment(news,reddit)),indent=2))
