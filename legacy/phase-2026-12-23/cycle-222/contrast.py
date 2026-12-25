"""Reconstruct matched decisions and estimate the effect of one available message."""
import csv,json,math,sys,hashlib
from collections import defaultdict,Counter
from pathlib import Path
P=Path(__file__).resolve().parent
D=(-2.5,-1.,-.5,.5)
COLS=('message_minus2.5','message_minus1.0','message_minus0.5','message_plus0.5')
def read(source):
    pairs=defaultdict(dict)
    for row in csv.DictReader(open(source)):
        role=row['button_role']
        assert role not in pairs[row['group_id']]
        pairs[row['group_id']][role]=row
    events=[]
    for group in pairs.values():
        s,r=group['Sender'],group['Receiver']
        d=float(s['consequence'].replace('£',''))
        mask=tuple(int(s[k]=='True') for k in COLS)
        seen=int(bool(r['selected_message']))
        assert seen==int(s['informed'])
        click=int(r['button_click'])
        assert seen==mask[D.index(d)] and s['request']==r['request']
        assert float(r['button_self'])==click and float(r['button_charity'])==d*click
        events.append((s['treatment'],mask,D.index(d),click))
    assert len(events)==756
    return events
def contrast(rows,j):
    sample=[(m,s,y) for _,m,s,y in rows if m[j] and not all(m)]
    treated=[(4*(s==j),y) for m,s,y in sample]
    control=[(4*(not m[s])/m.count(0),y) for m,s,y in sample]
    def avg(values):
        return sum(w*y for w,y in values)/sum(w for w,_ in values)
    a,b=map(avg,(treated,control))
    # Ratio-estimator influence contributions, iid experimental-pair approximation.
    nt,nc=sum(w for w,_ in treated),sum(w for w,_ in control)
    inf=[u*(y-a)/nt-v*(y-b)/nc for (u,y),(v,_) in zip(treated,control)]
    se=math.sqrt(sum(z*z for z in inf)*len(inf)/(len(inf)-1))
    return dict(eligible=len(sample),shown=sum(w>0 for w,_ in treated),silent=sum(w>0 for w,_ in control),
                press_shown=a,press_silent=b,private=a-b,donation=D[j]*(a-b),se=se)
if __name__=='__main__':
    rows=read(sys.argv[1]); train=[r for r in rows if r[0]!='Request + Punishment']
    test=[r for r in rows if r[0]=='Request + Punishment']
    fit=[contrast(train,j) for j in range(3)]
    best=max(range(3),key=lambda j:fit[j]['donation'])
    (P/'recipe.json').write_text(json.dumps({'target':best,'impact':D[best]},indent=2)+'\n')
    pick=json.loads((P/'recipe.json').read_text())['target']
    out={'sha256':hashlib.sha256(Path(sys.argv[1]).read_bytes()).hexdigest(),
         'split':[len(train),len(test)],'train':fit,'test':[contrast(test,j) for j in range(3)],
         'selected_test':contrast(test,pick),
         'patterns':{name:dict(Counter(''.join(map(str,m)) for _,m,s,y in part))
                     for name,part in [('train',train),('test',test)]},
         'world_counts':[sum(s==j for _,m,s,y in rows) for j in range(4)]}
    (P/'results.json').write_text(json.dumps(out,indent=2)+'\n')
    print(json.dumps({k:out[k] for k in ('train','selected_test','world_counts')},indent=1))
