import re,json,sys
from pathlib import Path
from collections import Counter
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import Ridge
from scipy.sparse import csr_matrix,hstack
def get(row,key):return re.search('<'+key+'>(.*?)</'+key+'>',row)[1].strip()
def read(path,seen):
    records=[];count=Counter()
    for line in Path(path).read_text().splitlines():
        a,b=[list(map(int,get(line,k).split())) for k in ('input','partner_input')]
        words=get(line,'dialogue').split(' <eos> ')
        first=words[0].startswith('YOU:')
        speaker=a if first else b;owner=b if first else a
        assert speaker[::2]==owner[::2]
        seq=tuple(re.sub(r'^(YOU|THEM):\s*','',w) for w in words)
        key=seq # Exclude same dialogue even if label or perspective differs.
        if key in seen:count['repeated']+=1;continue
        seen.add(key);count['included']+=1
        items=get(line,'output').split();allocation=None
        if len(items)==6 and all('=' in t for t in items):
            alloc=[int(t.split('=')[1]) for t in items]
            if all(x+y==n for x,y,n in zip(alloc[:3],alloc[3:],a[::2])):allocation=alloc[:3] if first else alloc[3:]
        records.append((speaker[::2],owner[1::2],speaker[1::2],seq[0],allocation))
    return records,dict(count)
def infer(train,test):
    def design(rows):
        return [' '.join([f'n{i}x{n}' for i,n in enumerate(c)]+[f'v{i}x{p}' for i,p in enumerate(o)]+['context'+'x'.join(map(str,c+o))]) for c,o,*_ in rows]
    ctxt=TfidfVectorizer().fit(design(train))
    words=TfidfVectorizer(ngram_range=(1,2),min_df=2).fit([r[3] for r in train])
    label=np.array([r[2] for r in train])
    def features(rs,utterance):
        base=ctxt.transform(design(rs))
        return hstack([base,words.transform([r[3] for r in rs])]).tocsr() if utterance else base
    return [Ridge(alpha=2,solver='lsqr').fit(features(train,use),label).predict(features(test,use)) for use in [False,True]]
def main(folder):
    seen=set();groups={};stats={}
    for name in ['train','val','test']:
        groups[name],stats[name]=read(Path(folder)/f'px199-{name}.txt',seen)
    # Validation is reserved; neither data nor targets used to tune the model.
    rows=groups['test'];pred=infer(groups['train'],rows)
    out=dict(splits=stats,agreements=sum(r[4] is not None for r in rows),
             mae=[float(np.abs(np.array([r[2] for r in rows])-p).mean()) for p in pred])
    Path('record-checks.json').write_text(json.dumps(out,indent=2)+'\n');print(out)
    return rows,pred
