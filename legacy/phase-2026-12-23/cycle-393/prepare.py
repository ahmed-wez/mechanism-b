"""Extract only Chicago item features and adjacent public display events; discard IPs."""
import tarfile,zipfile,io,json,re,sys,hashlib
from pathlib import Path
from collections import Counter
z=Path(sys.argv[1]).read_bytes()
with zipfile.ZipFile(io.BytesIO(z)) as archive:
    t=tarfile.open(fileobj=io.BytesIO(archive.read('entree_data.tar.gz')))
def lines(f):return t.extractfile(f).read().decode('latin1').splitlines()
features={int(i):s for i,s in (l.split('\t',1) for l in lines('entree/data/features.txt') if l.strip())}
items={}
for l in lines('entree/data/chicago.txt'):
    i,_,codes=l.split('\t');items[int(i)]=list(map(int,codes.split()))
events=Counter();audit=Counter()
for f in sorted(v for v in t.getnames() if '/session.' in v):
    quarter=f.split('.')[-1]
    for line in lines(f):
        if not line.strip():continue
        audit['sessions']+=1
        records=line.split('\t')[3:]
        for a,b in zip(records,records[1:]):
            if not re.fullmatch(r'\d+[L-T]',a):audit['unusable_source']+=1;continue
            if not re.fullmatch(r'\d+[L-T]?',b):audit['unobserved_next']+=1;continue
            start=int(a[:-1]);end=int(b.rstrip('LMNOPQRST'))
            if start not in items or end not in items:audit['unknown_item']+=1;continue
            events[quarter,start,a[-1],end]+=1
Path('events.json').write_text(json.dumps([list(k)+[n] for k,n in sorted(events.items())],separators=(',',':')))
Path('instrument.json').write_text(json.dumps(dict(items=items,features=features)))
print(json.dumps(dict(sha256=hashlib.sha256(z).hexdigest(),counts=audit,transitions=sum(events.values()),aggregates=len(events)),indent=1))
