"""Check the complete live action port across scientific and beneficiary revisions."""
from migration import minimize,Path,json,A
from itertools import product
from fractions import Fraction as F

def build(science,events,override):
    states=[(0,0,0,0,0,False)];tr=[];outs=[];ids={states[0]:0}
    for h,y,active,site,s,amended in states:
        outs.append((active,y if amended and override else active,*science[1][s]))
        row=[]
        for event in events:
            if isinstance(event,int):
                u,v=divmod(event,2)
                nxt=(h^u,y^v,active^(v if site else u),site,science[0][s][event],amended)
            else:
                nxt=(h,y,y if event=='retro' else active,1,s,True)
            if nxt not in ids:ids[nxt]=len(states);states.append(nxt)
            row.append(ids[nxt])
        tr.append(row)
    partition=minimize(tr,outs)
    reps=[partition.index(i) for i in range(max(partition)+1)]
    return [[partition[j] for j in tr[i]] for i in reps],[outs[i] for i in reps]
def verify(spec,M):
    todo=[(0,0,())];seen={(0,0)};p={}
    for i,j,trace in todo:
        if spec[1][i][:2]!=M[1][j][:2]:return False,list(trace)
        p[j]=i
        for a,(s,t) in enumerate(zip(spec[0][i],M[0][j])):
            if (s,t) not in seen:
                seen.add((s,t));todo.append((s,t,trace+(a,)))
    return True,p
def main():
    constant=([[0]*4],[()]);science=json.loads(Path('child-3.json').read_text())['machine']
    out={}
    for name,instr in [('fixed',[]),('prospective',['pros']),('retrospective',['retro']),('both',['pros','retro'])]:
        events=[*A,*instr];spec=build(constant,events,False)
        protected=build(science,events,False);private=build(science,events,True)
        ok,p=verify(spec,protected);valid,w=verify(spec,private)
        assert ok
        out[name]=dict(spec_states=len(spec[0]),protected=len(protected[0]),private=len(private[0]),private_passes=valid,
                       witness=None if valid else w)
        if name=='both':
            # Package the actual controller and check it after deserialization at the final port.
            Path('scope-child.json').write_text(json.dumps(protected,separators=(',',':')))
            restored=json.loads(Path('scope-child.json').read_bytes())
            # build() uses tuples; validate list outputs on both sides via JSON round trip.
            assert verify(json.loads(json.dumps(spec)),restored)[0]
    # A revision follows n equally likely earlier changes. Further V parity affects
    # both compared actions identically; enumerate two future changes explicitly.
    den=0;dam=0;gain=0
    for n in range(1,5):
        for hist in product(range(4),repeat=n+2):
            w=32**(4-n)
            for a in hist:w*=11 if a in (0,3) else 5
            def call(M,evt):
                q=0
                for a in (*hist[:n],evt,*hist[n:]):q=M[0][q][a]
                return M[1][q][1]
            safe=call(protected,4);owner=call(private,4);site=sum(a%2 for a in hist)%2
            assert owner==site and call(private,5)==call(protected,5)==site
            den+=w;dam+=w*(safe!=owner);gain+=w*((owner==site)-(safe==site))
    out['prospective_trial']=dict(secondary_disagreement=str(F(dam,den)),extra_founder_success=str(F(gain,4*den)))
    print(out);Path('revisions.json').write_text(json.dumps(out,indent=2)+'\n')
if __name__=='__main__':main()
