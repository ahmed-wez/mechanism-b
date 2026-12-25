"""Run the no-source descendant, then evaluate and commission matched side records."""
from inheritance import ROOT,OLD,records,decode,compact,candidate,box,inside,actual_profile,encode
from archive import choices
from statsmodels.datasets import co2
from math import prod
import json,struct

def predictions(interval,base_ok):
    return [base_ok]+[bool(interval and interval[0]<=k<=interval[1]) for k in range(-128,128)]

def main():
    entries=list(records())
    catalog=json.loads((ROOT/'catalog.json').read_text())
    model=json.loads((OLD/'monitor.json').read_text())
    descendant=[];local=[]
    for day,blob in entries:
        if blob[:1] in (b'S',b'C'):
            base=b'C'+blob[1:9];ok=blob[:1]==b'C'
        else:
            x=decode(blob,16);base=compact(x);ok=inside(x[1:-1],box(base))
        descendant.append(base if ok and len(base)<len(blob) else blob)
        err=max(abs(a-b) for a,b in zip(decode(base,16),decode(blob,16)))
        local.append(base if err<=5 and len(base)<len(blob) else blob)
    streams={}
    for name,blobs in [('ancestry',descendant),('local',local)]:
        streams[name]=b''.join(bytes([len(b)])+b for b in blobs)
        (ROOT/(name+'.bin')).write_bytes(streams[name])
    # Evaluation starts here. Raw observations were unavailable above and in inverse.py.
    data=co2.load_pandas().data.co2
    rank=0;card=1;flags=0;payload=bytearray();damage=[0,0,0];extra=0
    side_witnesses=json.loads((ROOT/'witnesses.json').read_text())
    for i,(day,b) in enumerate(entries):
        x=[round(float(v)*10) for v in data.loc[day:].iloc[:16]]
        assert encode(x)==b
        base=compact(x);p=actual_profile(x);base_ok=inside(x[1:-1],box(base))
        for q,pred in enumerate([descendant[i],local[i],base]):
            damage[q]+=int(not inside(x[1:-1],box(pred)) if pred[:1] in (b'S',b'C') else decode(pred,16)!=x)
        if day in catalog:
            group=catalog[day];rank=rank*len(group)+group.index(p);card*=len(group)
            extra+=(len(group)-1).bit_length()
            for w in side_witnesses[day]:
                for label in ('safe','unsafe'):
                    v=w[label]
                    saved,_=choices(v,model,5)
                    assert saved['redesigned']==b
                    assert inside(v[1:-1],box(candidate(base,w['k'])))==(label=='safe')
        payload.extend(bytes([len(base)])+base+struct.pack('bb',*(p or [1,0])))
        flags|=int(base_ok)<<i
    payload.extend(flags.to_bytes((len(entries)+7)//8,'big'))
    witness_bits=(card-1).bit_length()
    (ROOT/'supplement.bin').write_bytes(rank.to_bytes((witness_bits+7)//8,'big'))
    (ROOT/'private-research.bin').write_bytes(payload)
    # Second consumer reconstructs answer vectors from either handoff.
    packed=int.from_bytes((ROOT/'supplement.bin').read_bytes(),'big')
    actual_rank={}
    for day,pool in reversed(list(catalog.items())):
        packed,j=divmod(packed,len(pool));actual_rank[day]=pool[j]
    assert packed==0
    private=(ROOT/'private-research.bin').read_bytes()
    offset=0
    for i,(day,b) in enumerate(entries):
        size=private[offset];base=private[offset+1:offset+1+size]
        a,h=struct.unpack('bb',private[offset+1+size:offset+3+size]);offset+=3+size
        private_preds=predictions([a,h] if a<=h else [],bool(int.from_bytes(private[-9:],'big')&(1<<i)))
        if day in catalog: protected=predictions(actual_rank[day],b[:1]==b'C')
        else:
            x=decode(b,16)
            protected=predictions(actual_profile(x),inside(x[1:-1],box(base)))
        raw=[round(float(v)*10) for v in data.loc[day:].iloc[:16]]
        assert all(u==v==inside(raw[1:-1],box(candidate(base,k)))
                   for k,u,v in zip([None,*range(-128,128)],private_preds,protected))
    assert offset+9==len(private)
    out=dict(local_bytes=len(streams['local']),ancestry_bytes=len(streams['ancestry']),
             violation_counts=damage,profiles_joint=card,bits_joint=witness_bits,
             bits_separate=extra,private_research_bytes=len(private),
             research_questions=len(entries)*257,protected_augmented=len(streams['ancestry'])+(witness_bits+7)//8)
    print(out)
    (ROOT/'comparison.json').write_text(json.dumps(out,indent=2))

if __name__=='__main__':main()
