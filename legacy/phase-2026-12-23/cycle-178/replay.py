"""Compile the optimum into an external adviser and run a reloaded local actuator."""
from pathlib import Path
from itertools import permutations,product
from fractions import Fraction as F
import json,numpy as np
from channel import ROOT,DEN,RAD,ACTIONS,LAYOUT,BOOKS,branches,branch_values,child,parent,leaf,transition

def compile_image(book):
    index=BOOKS.index(book)
    def build(s,t):
        if t==0:
            w=tuple(map(int,np.array(s)@transition))
            commissions={}
            for j,h in permutations(range(3),2):
                q=min(ACTIONS,key=lambda q:branch_values(w,q,lambda v:leaf(v,j,h))[index])
                msgs=[]
                for v,g in branches(w,q):
                    if not g:msgs.append(None);continue
                    def price(u):
                        if any(n and not (u>>int(l[j])&1) for n,l in zip(v,LAYOUT)):return float('inf')
                        z=u.bit_count()
                        p=(0 if z==1 else 2*z)*sum(v)
                        e=4*sum(v) if z==1 else 2*sum(n for n,l in zip(v,LAYOUT) if not u>>int(l[h])&1)
                        return p*RAD+e
                    msgs.append(book.index(min(book,key=price)))
                commissions[f'{j}{h}']=[q,msgs]
            return commissions
        q=min(ACTIONS,key=lambda q:branch_values(s,q,lambda v:parent(v,t-1))[index])
        return [q,[build(v,t-1) if g else None for v,g in branches(s,q)]]
    return json.loads(json.dumps(build(ROOT,3)))

def observe(q,l,e):return 2*e if l[q[1]]==q[0] else 1

def execute(book):
    image=compile_image(book)
    Path('adviser-'+str(len(book))+'.json').write_text(json.dumps(image,separators=(',',':')))
    # Separated decoder is implemented by eight recipes per message. Each byte encodes
    # a fill bit and zero or one physical pulse at the calibrated address.
    cues=list(product((0,1),repeat=3));table=[]
    for u in book:
        for x in cues:
            poss={b for k,b in enumerate(x) if u>>k&1}
            if len(poss)==1:base=next(iter(poss));pulse=-1
            else:base=int(sum(x)>1);pulse=x.index(1-base)
            table.append(4*base+pulse+1)
    local=bytes(table)
    Path('actuator-'+str(len(book))+'.bin').write_bytes(local)
    local=Path('actuator-'+str(len(book))+'.bin').read_bytes()
    counts=np.zeros(4,dtype=np.int64)
    flipped=np.zeros(3,dtype=np.int64)
    def walk(tree,i,mult):
        if isinstance(tree,list):
            q,kids=tree
            for e,nxt in enumerate(kids):
                factor=observe(q,LAYOUT[i],e)
                if factor:walk(nxt,i,mult*factor)
            return
        for l2,weight in enumerate(transition[i]):
            if not weight:continue
            l=LAYOUT[l2]
            for j,h in permutations(range(3),2):
                q,msgs=tree[f'{j}{h}']
                for e in (0,1):
                    scale=mult*int(weight)*observe(q,l,e)
                    if not scale:continue
                    msg=msgs[e];u=book[msg]
                    for c,x in enumerate(cues):
                        b,p=divmod(local[8*msg+c],4);pulse=p-1
                        op=b^int(pulse==l[j]);oh=b^int(pulse==l[h])
                        assert op==x[l[j]]
                        if len(book)==4:
                            # Late delegate transmits only whether to inhibit the portable pulse.
                            base=int(sum(x)>1);minor=x.index(1-base) if 0<sum(x)<3 else -1
                            veto=minor>=0 and not (u>>minor&1)
                            assert b==base and pulse==(-1 if veto else minor)
                            changed=minor if veto else -1
                            flipped[:]+=scale*np.array([changed>=0,(base^(changed==l[j]))!=x[l[j]],
                                                       (base^(changed==l[h]))!=x[l[h]]],dtype=int)
                        counts[:]+=np.array([1,int(pulse>=0),int(oh!=x[l[h]]),int(msg!=book.index(7))])*scale
    for i in range(6):walk(image,i,1)
    assert counts[0]==DEN
    rates=[str(F(int(v),DEN)) for v in counts[1:]]
    if len(book)==4:
        Path("fault.json").write_text(json.dumps([str(F(int(v),DEN)) for v in flipped]))
    return dict(pulses=rates[0],harm=rates[1],specific_advice=rates[2],table_bytes=len(local))
if __name__=='__main__':
    r=json.loads(Path('results.json').read_text())['3'];out=[]
    for row in r[:4]:
        entry=execute(tuple(row['book']))
        assert entry['pulses']==row['pulses'] and entry['harm']==row['harm']
        out.append(entry)
    Path('replay.json').write_text(json.dumps(out,indent=2));print(out)
