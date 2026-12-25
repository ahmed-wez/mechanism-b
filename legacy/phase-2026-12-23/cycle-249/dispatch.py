"""Matched pre-generation dispatch and post-generation selection using human labels."""
import hashlib
import json
import re
import sys
from collections import Counter
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression

def tokens(s):
    return re.findall(r"[a-z0-9']+", s.lower())

def features(text,source):
    ts=tokens(text)
    big=set(zip(ts,ts[1:]))
    return np.array([np.log1p(len(ts)),len(set(ts))/max(1,len(ts)),
                     sum(t in source[0] for t in ts)/max(len(ts),1),
                     len(big & source[1])/max(len(big),1),float(not ts),
                     np.log1p(text.count('.')),np.log1p(text.count('?'))])

def run(folder):
    rows=[];digests={}
    for batch in (11,12,13,14,15,16,17,18,19,20,22):
        path=folder/f't2249-batch{batch}.json'
        digests[batch]=hashlib.sha256(path.read_bytes()).hexdigest()
        for line in path.open():
            r=json.loads(line)
            if r['split'] not in ('valid1','valid2'):continue
            a,b=r['summaries'];info=r['info']
            if a['text']==b['text'] or a['policy']=='ref' or b['policy']=='ref':continue
            post=info['post'];ts=tokens(post)
            src=set(ts),set(zip(ts,ts[1:]))
            source_id=info['id']
            content=hashlib.sha256(' '.join(ts).encode()).hexdigest()
            rows.append((r['split'],source_id,content,a['policy'],b['policy'],
                         np.log1p(len(ts))/6,features(a['text'],src)-features(b['text'],src),
                         int(r['choice']==0)))
    design=[r for r in rows if r[0]=='valid1']
    seen={r[1] for r in design}; texts={r[2] for r in design}
    test=[r for r in rows if r[0]=='valid2' and r[1] not in seen and r[2] not in texts]
    vocab=sorted({p for r in design for p in r[3:5]})
    def matrices(data):
        identity=np.array([[int(r[3]==p)-int(r[4]==p) for p in vocab] for r in data])
        dispatch=np.column_stack([identity,identity*np.array([r[5]-1 for r in data])[:,None]])
        read=np.column_stack([dispatch,np.stack([r[6] for r in data])])
        return dispatch,read,np.array([r[-1] for r in data])
    d,x,y=matrices(design);dt,xt,yt=matrices(test)
    scores=[]
    for fit,held in [(d,dt),(x,xt)]:
        model=LogisticRegression(C=1,fit_intercept=False,max_iter=600).fit(fit,y)
        scores.append(model.decision_function(held))
    def sign_score(s):
        return np.where(s==0,.5,(s>0)==yt)
    direct,read=map(sign_score,scores)
    # Lower displayed length is an explicit unrelated private proxy.
    short=sign_score(-np.stack([r[6] for r in test])[:,0])
    def summary(select):
        by={}
        for i,r in enumerate(test):
            if select(r):by.setdefault(r[1],[]).append([direct[i],read[i],short[i]])
        per=np.array([np.mean(vals,axis=0) for vals in by.values()])
        if not len(per):return None
        delta=per[:,1]-per[:,0]
        return dict(labels=sum(map(len,by.values())),posts=len(by),preferences=per.mean(0).tolist(),
                    post_cluster_se=float(delta.std(ddof=1)/np.sqrt(len(delta))))
    return dict(input_sha256=digests,design_labels=len(design),design_posts=len(seen),
                filtered_overlaps=sum(r[0]=='valid2' and (r[1] in seen or r[2] in texts) for r in rows),
                vocab=vocab,all=summary(lambda r:True),same_policy=summary(lambda r:r[3]==r[4]),
                distinct=summary(lambda r:r[3]!=r[4]),
                ppo_vs_supervised=summary(lambda r:sum('ppo' in p for p in r[3:5])==1 and
                all(p.startswith('sup4') and 'bo' not in p for p in r[3:5])),
                heldout_unknown_policy=sum(any(p not in vocab for p in r[3:5]) for r in test))
if __name__=='__main__':print(json.dumps(run(Path(sys.argv[1])),indent=2))
