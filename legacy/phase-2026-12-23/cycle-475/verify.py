"""Enumerate terminal actions and attainable approval counts; verify primal and dual."""
import json
from fractions import Fraction as F
from pathlib import Path
from sklearn.datasets import load_wine
from sklearn.model_selection import train_test_split

here=Path(__file__).resolve().parent
data=load_wine()
fit,hold=train_test_split(list(range(len(data.target))),test_size=.35,random_state=475,stratify=data.target)
art=json.loads((here/'successors.json').read_text())
results=json.loads((here/'results.json').read_text())
cuts=art['thresholds']
def npos(ids):
    return sum(int(data.target[i]==0) for i in ids)
N=npos(fit)
M=len(fit)-N
def payoff(fp,tp,p,c):
    return (1-p)*(1-(1+c)*fp)+p*(2*tp-1)
out={}
for key,entry in art['controllers'].items():
    depth=int(key[-1])
    c=3 if 'protective' in key else 1
    denominator=(c+3)//2
    p=F(entry['prior'])
    def enum(ids,steps,used):
        pos=npos(ids)
        neg=len(ids)-pos
        actions={0,denominator}
        if 'reset' in key:
            actions.add(1)
            def value(k):
                vals=[]
                for prior in (F(1,5),F(4,5)):
                    a,b=(1-prior)*neg/M,prior*pos/N
                    if a+b:
                        q=F(k,denominator)
                        vals.append((a*(1-(1+c)*q)+b*(2*q-1))/(a+b))
                return min(vals)
            top=max(map(value,actions))
            actions={k for k in actions if value(k)==top}
        pairs={(k*neg,k*pos) for k in actions}
        if steps:
            for j,t in enumerate(cuts):
                if j in used:continue
                lo=[i for i in ids if data.data[i,j]<=t]
                hi=[i for i in ids if data.data[i,j]>t]
                if not lo or not hi:continue
                l=enum(lo,steps-1,used|{j})
                r=enum(hi,steps-1,used|{j})
                pairs.update((a+b,x+y) for a,x in l for b,y in r)
        return pairs
    pairs=enum(fit,depth,set())
    upper=max(payoff(F(a,denominator*M),F(b,denominator*N),p,c) for a,b in pairs)
    for subset,name in [(fit,'fit'),(hold,'test')]:
        pos=npos(subset)
        count=[0,0]
        for w,tree in entry['plans']:
            for i in subset:
                node=tree
                while node[0]=='read':
                    j=node[1]
                    node=node[3] if data.data[i,j]>cuts[j] else node[2]
                count[int(data.target[i]==0)]+=F(w)*F(node[1])
        fp,tp=count[0]/(len(subset)-pos),count[1]/pos
        lower=min(payoff(fp,tp,x,c) for x in (F(1,5),F(4,5)))
        assert fp==F(results[key][name]['false_auth']) and tp==F(results[key][name]['true_auth'])
        if name=='fit':assert upper==lower
    out[key]=dict(distinct_count_pairs=len(pairs),upper=str(upper))
print(json.dumps(out,indent=2))
