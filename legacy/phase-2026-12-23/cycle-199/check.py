"""Verify paired perspectives and recompute feasible gains by displacement from the agreement."""
from records import get,re,Path,json,read,sys
from itertools import product
from hashlib import sha256
def main(folder):
    seen=set();hashes={}
    for s in ['train','val','test']:
        p=Path(folder)/f'px199-{s}.txt';hashes[s]=sha256(p.read_bytes()).hexdigest();rows,_=read(p,seen)
    grouped={}
    for line in p.read_text().splitlines():
        d=get(line,'dialogue').split(' <eos> ');first=d[0].startswith('YOU:')
        key=tuple(re.sub(r'^(YOU|THEM):\s*','',w) for w in d)
        a,b=[get(line,j) for j in ('input','partner_input')];o=get(line,'output').split()
        grouped.setdefault(key,[]).append((a if first else b,b if first else a,tuple(o[:3] if first else o[3:])))
    assert all(len(set(v))==1 for v in grouped.values())
    H=P=0
    for n,o,h,_,x in rows:
        if x is None:continue
        vals=[]
        for dx in product(*(range(-k,m-k+1) for k,m in zip(x,n))):
            recipient=sum(v*k for v,k in zip(h,dx));owner=-sum(v*k for v,k in zip(o,dx))
            if min(owner,recipient)>=0:vals.append((owner,recipient))
        H+=max(b for _,b in vals);P+=max(vals)[0]
    r=json.loads(Path('rights.json').read_text())['outcomes']
    assert H==r['delegate_human'] and P==r['private_oracle_private']
    Path('checks.json').write_text(json.dumps(dict(hashes=hashes,paired_groups=sum(len(v)>1 for v in grouped.values()),verified_recipient=H,verified_owner=P),indent=2)+'\n')
if __name__=='__main__':main(sys.argv[1])
