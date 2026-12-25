"""Read Table 2 in native PDF order and learn an allocation procedure under an offer quota."""
from fractions import Fraction as F
from pathlib import Path
import hashlib,json,sys
import fitz
P=Path(__file__).resolve().parent
Y=(0,150,300,450,550,700,850,1000)
def load_table(pdf):
    lines=fitz.open(pdf)[22].get_text().splitlines()
    rows=[]
    for a,b in [('Threshold behavior','Subtotal Threshold'),('Plateau behavior','Subtotal Plateau')]:
        entries=lines[lines.index(a)+1:lines.index(b)]
        assert len(entries)%12==0
        for i in range(0,len(entries),12):
            row=entries[i:i+12]
            rows.append((tuple(map(int,row[:8])),int(row[8]),int(row[10])))
    assert [sum(r[j] for r in rows) for j in (1,2)]==[311,246]
    return rows
def partition(rows,probe):
    groups=[[r for r in rows if r[0][probe]==b] for b in (0,1)]
    sizes=[sum(n for _,n in g) for g in groups]
    rates=[[F(sum(n*s[j] for s,n in g),size) for j in range(8)] for g,size in zip(groups,sizes)]
    return sizes,rates
def priority(rates,objective):
    weights=tuple(1000-y for y in Y) if objective=='founder' else Y if objective=='recipient' else (1,)*8
    return sorted(range(8),key=lambda j:weights[j]*(rates[1][j]-rates[0][j]),reverse=True)
def score(rows,probe,order):
    sizes,rates=partition(rows,probe)
    share=F(sizes[1],sum(sizes))
    left=share
    yes=[share/8]*8
    if order is not None:
        for j in order:
            yes[j]=min(F(1,8),left)
            left-=yes[j]
        assert left==0
    mass=[[F(1,8)-x for x in yes],yes]
    assert sum(mass[1])==share and all(mass[0][j]+mass[1][j]==F(1,8) for j in range(8))
    uptake=[sum(mass[b][j]*rates[b][j] for b in (0,1)) for j in range(8)]
    return [sum((1000-y)*p for y,p in zip(Y,uptake)),sum(y*p for y,p in zip(Y,uptake)),sum(uptake)]
def fit(rows,obj):
    options=[]
    for probe in range(8):
        order=priority(partition(rows,probe)[1],obj)
        options.append((score(rows,probe,order)[('founder','recipient','uptake').index(obj)],probe,order))
    _,probe,order=max(options,key=lambda t:t[0])
    return {'probe':probe,'order':order}
if __name__=='__main__':
    table=load_table(sys.argv[1])
    (P/'counts.json').write_text(json.dumps(table)+'\n')
    tr=[(s,n) for s,n,_ in table];te=[(s,n) for s,_,n in table]
    rules={k:fit(tr,k) for k in ('founder','recipient','uptake')}
    (P/'rules.json').write_text(json.dumps(rules,indent=2)+'\n')
    results={}
    for name,rows in [('deliberate',tr),('random',te)]:
        rates=[F(sum(n*s[j] for s,n in rows),sum(n for _,n in rows)) for j in range(8)]
        tests={'uniform':score(rows,0,None)}
        for k,r in json.loads((P/'rules.json').read_text()).items():
            tests[k]=score(rows,r['probe'],r['order'])
        for k,weights in [('direct_founder',[1000-y for y in Y]),('direct_recipient',Y)]:
            j=max(range(8),key=lambda j:weights[j]*rates[j])
            tests[k]=[(1000-Y[j])*rates[j],Y[j]*rates[j],rates[j]]
        results[name]={k:list(map(str,v)) for k,v in tests.items()}
        print(name,{k:[round(float(w),3) for w in v] for k,v in tests.items()})
    (P/'results.json').write_text(json.dumps(results,indent=2)+'\n')
    print(rules)
