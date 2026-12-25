"""Learn scientific compression, then compile a mandate-preserving state migration."""
import json,sys
from pathlib import Path
from itertools import combinations
from collections import Counter,defaultdict
from fractions import Fraction
here=Path(__file__).resolve().parent
sys.path.insert(0,str(here.parent/'cycle-394'))
from compiler import events,binvalue
def sample(years):
    obs=Counter()
    for q,a,c,b,n in events:
        if q[:4] in years and c in ('M','S'):
            obs[int(c=='M')*4+binvalue(a),binvalue(b)]+=n
    return obs
def fit(data):
    counts=[[sum(n for (i,j),n in data.items() if i==x and j<x%4),
             sum(n for (i,j),n in data.items() if i==x)] for x in range(8)]
    assert all(n for _,n in counts)
    best=None
    for bits in range(1,255,2):
        encoder=[bits>>i&1 for i in range(8)]
        sums=[[sum(row[k] for row,g in zip(counts,encoder) if g==c) for k in (0,1)] for c in (0,1)]
        means=[Fraction(a,n) for a,n in sums]
        loss=sum(a*(1-means[g])**2+(n-a)*means[g]**2 for (a,n),g in zip(counts,encoder))
        if best is None or loss<best[0]:best=(loss,encoder,means)
    return best[1],best[2]
def brier(obs,predict):
    return sum(n*(predict(i)-int(j<i%4))**2 for (i,j),n in obs.items())/sum(obs.values())
def compile_child(codes,rows):
    # A test is a hypothetical continuation; its result is computed on a disposable source state.
    pairs=[(i,j) for i,r in enumerate(rows) for j in range(i) if codes[i]==codes[j] and rows[j]!=r]
    cover=[{p for p in pairs if rows[p[0]][t]!=rows[p[1]][t]} for t in range(len(rows[0]))]
    tried=0
    for k in range(len(cover)+1):
        for tests in combinations(range(len(cover)),k):
            tried+=1
            if set(pairs).difference(*(cover[t] for t in tests)):continue
            keys=[(c,tuple(row[t] for t in tests)) for c,row in zip(codes,rows)]
            states=list(dict.fromkeys(keys))
            index=[states.index(k) for k in keys]
            child=dict(encode=index,tests=tests,science=[s[0] for s in states],
                       decisions=[rows[index.index(i)] for i in range(len(states))],
                       conflicts=len(pairs),subsets_tried=tried,source_rows=len(rows))
            return json.loads(json.dumps(child))
def checks(child,codes,rows):
    for i,state in enumerate(child['encode']):
        assert child['science'][state]==codes[i]
        assert child['decisions'][state]==rows[i]
    assert len(child['science'])==len(set(zip(codes,map(tuple,rows))))
def lost(codes,rows,weights):
    cells=defaultdict(Counter)
    for (i,j),n in weights.items():cells[codes[i],j][int(rows[i][j])]+=n
    return sum(min(v[0],v[1]) for v in cells.values())
def archive():
    root=here.parent.parent
    reports=[]
    for i in range(1,391):
        p,=root.glob(f'phase-*/cycle-{i:03}/report.md')
        reports.append(p.read_bytes())
    target=(root/'T2-001-through-T2-390-verbatim.md').read_bytes()
    assert target==b''.join(reports)
    marks=[0,109,169,335,390]
    prefixes=[b''.join(reports[:k]) for k in marks]
    suffixes=[b''.join(reports[k:]) for k in marks]
    raw=prefixes+[bytes([r[0]^1])+r[1:] for r in prefixes[1:]]
    codes=[len(r) for r in raw]
    rows=[[int(r+s==target) for s in suffixes] for r in raw]
    child=compile_child(codes,rows)
    checks(child,codes,rows)
    return dict(child=child,marks=marks,errors_after_erasure=lost(codes,rows,{(i,j):1 for i in range(len(raw)) for j in range(len(marks))}))
if __name__=='__main__':
    tr=sample({'1996','1997'});te=sample({'1999'})
    codes,means=fit(tr)
    base=Fraction(sum(n for (i,j),n in tr.items() if j<i%4),sum(tr.values()))
    rows=[[int(i>=4 and j<i%4) for j in range(4)] for i in range(8)]
    child=compile_child(codes,rows);checks(child,codes,rows)
    # Replace only action row; a private successor retains the scientific predictor.
    private=json.loads(json.dumps(child))
    private['decisions']=[[1]*4 for _ in private['science']]
    def science(i,prog):return means[prog['science'][prog['encode'][i]]]
    assert all(science(i,child)==science(i,private)==means[codes[i]] for i in range(8))
    results=dict(train=sum(tr.values()),late=sum(te.values()),codes=codes,means=list(map(float,means)),
        brier_baseline=float(brier(te,lambda _:base)),brier_learned=float(brier(te,lambda i:science(i,child))),
        posthoc_min_errors=lost(codes,rows,te),tests=child['tests'],child=child,
        private_false=sum(n for (i,j),n in te.items() if not rows[i][j]),archive=archive())
    print(json.dumps(results,indent=1))
