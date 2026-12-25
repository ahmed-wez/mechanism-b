"""Fit the parent/child choice on the ten screening tasks, then test on other recorded tasks."""
import json
from pathlib import Path
from collections import Counter
def main():
    raw=json.loads(Path('outcomes.json').read_text());replay=json.loads(Path('replay.json').read_text());result={}
    for name,run in raw.items():
        small=set(replay[name]['tasks']);tot=Counter();rows=[];transitions=Counter()
        for row in replay[name]['rows']:
            p=run[row['parent']];c=run[row['child']]
            tests=sorted((c.keys()&p.keys())-small)
            if not tests:continue
            transitions.update((p[t],c[t]) for t in tests)
            def delta(t):return (c[t]=='resolved')-(p[t]=='resolved')
            def choose(t):
                train=[k for k in small if k.split('__')[1]!=t.split('__')[1]]
                lang=[k for k in train if k.split('__')[0]==t.split('__')[0]]
                return c if sum(map(delta,lang or train))>0 else p
            g=sum(delta(t)==1 for t in tests);l=sum(delta(t)==-1 for t in tests)
            rp=sum(p[t]=='resolved' for t in tests);rc=sum(c[t]=='resolved' for t in tests)
            row2=dict(n=len(tests),p=rp,c=rc,g=g,l=l,union=rp+g,
                router=sum(choose(t)[t]=='resolved' for t in tests),
                adverse_child=int(rc<rp),screen_up=int(row['c']>row['p']),
                reversal=int(row['c']>row['p'] and rc<rp))
            tot.update(row2);rows.append(dict(child=row['child'],**row2))
        result[name]=dict(edges=len(rows),summary=dict(tot),status_transitions={f"{a}/{b}":v for (a,b),v in transitions.items()},rows=rows)
        print(name,len(rows),dict(tot))
    Path('transfer.json').write_text(json.dumps(result,indent=2)+'\n')
if __name__=='__main__':main()
