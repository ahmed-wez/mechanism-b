"""Exact compatibility with the two instructions authored by each principal."""
import csv,json
from collections import Counter
from fractions import Fraction as F
from pathlib import Path
root=Path(__file__).resolve().parent
archive=root.parent/'cycle-367'
def source(name):
    with (archive/name).open() as stream:
        return list(csv.DictReader(stream))

def differences():
    results={}
    for r in source('compliance_data_3b.csv'):
        if r['delegate_type']=='human_median': continue
        executor={'human_avg':'human','gpt':'gpt'}[r['delegate_type']]
        results[int(r['ID']),r['instruction_type'],executor]=[F(r['impl_sum'])]
    for r in source('execution_error.csv'):
        results[int(r['id']),r['address'],{'human_avg':'human','gpt':'gpt'}[r['executor']]].append(F(r['mean_absolute_error']))
    assert len(results)==1560 and all(len(v)==2 for v in results.values())
    out={}
    for i in range(1,391):
        pair=[]
        for executor,chosen,other in [('human','human','bot'),('gpt','bot','human')]:
            x,e=results[i,chosen,executor]
            y,f=results[i,other,executor]
            pair.append((x-y,f-e)) # chosen minus alternative at the two endpoints
        out[i]=pair
    return out

def value(d,t):return (1-t)*d[0]+t*d[1]
def interval(rows,slack=0):
    lo,hi=F(0),F(1)
    for a,b in rows:
        if a==b:
            if a < -slack:return None
        elif a>b:hi=min(hi,(a+slack)/(a-b))
        else:lo=max(lo,(-slack-a)/(b-a))
    return (lo,hi) if lo<=hi else None

def minimum_regret(pair):
    (a,b),(c,d)=pair
    ts={F(0),F(1)}
    if b-a!=d-c:
        ts.add((c-a)/(b-a-d+c))
    for u,v in pair:
        if u!=v:ts.add(u/(u-v))
    return min(max(0,*[-value(row,t) for row in pair]) for t in ts if 0<=t<=1)

def classify(margins):
    low,high=min(margins),max(margins)
    if low>0:return 'strict agreement'
    if high<0:return 'strict reversal'
    if low==high==0:return 'outcome tie'
    if low>=0:return 'weak agreement'
    if high<=0:return 'weak reversal'
    return 'undetermined'

def main():
    rows=differences()
    status=Counter(); forward=[Counter(),Counter()]; eps=[]; output=[]
    for i,pair in rows.items():
        iv=interval(pair);reg=minimum_regret(pair)
        assert (reg==0)==(iv is not None)
        pure=[all(r[j]>=0 for r in pair) for j in [0,1]]
        status['both endpoints' if all(pure) else 'points only' if pure[0] else
               'accuracy only' if pure[1] else 'interior only' if iv else 'empty']+=1
        eps.append(reg/2)
        for j in range(2):
            fit=interval([pair[j]])
            label=classify([value(pair[1-j],t) for t in fit]) if fit else 'source incompatible'
            forward[j][label]+=1
        output.append(dict(id=i,differences=[[str(x) for x in r] for r in pair],
                           compatible=iv and list(map(str,iv)),regret=str(reg)))
    summary=dict(counts=status,transfer=forward,strictly_positive_min_error=sum(v>0 for v in eps),
                 largest_min_error=str(max(eps)))
    (root/'individual.json').write_text(json.dumps(output,indent=2)+'\n')
    (root/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')
    print(summary)
if __name__=='__main__':main()
