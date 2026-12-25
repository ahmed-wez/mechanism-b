"""Verify local consent incentives for the compiled procedure before its public draw."""
from relay import *
def main():
    data=json.loads((D/'relay.json').read_text());genome=data['genome']
    signs=(-1,1);f,b=F(3,4),F(1,2);local={}
    for s in product(signs,repeat=2):
        vals=[F(0),F(0)]
        for origin,first,second,sg in genome:
            vals[origin]+=sg*s[origin]**first*s[1-origin]**second*f*b/2
        assert sum(vals)==0
        local[s]=vals
    # Uniform independent signs. Enumerate both agents' acceptance decisions at each type.
    eq=[]
    for a,bp in product(range(4),repeat=2):
        strategies=(a,bp);stable=True;trade=0
        for i in (0,1):
            for index,typ in enumerate(signs):
                gain=0
                for j,other in enumerate(signs):
                    s=(typ,other) if i==0 else (other,typ)
                    if strategies[1-i]>>j&1:gain+=local[s][i]/2
                accept=strategies[i]>>index&1
                if (accept and gain<0) or (not accept and gain>0):stable=False
        if stable:
            trade=F(a.bit_count()*bp.bit_count(),4);eq.append([a,bp,str(trade)])
    values=[[sum(local[s][i] for s in local if s[i]==sg)/2 for sg in signs] for i in (0,1)]
    loss=sum(max(-v,0) for v in sum(values,[]))/2
    gain=sum(sum(s[i]*u for i,u in enumerate(local[s])) for s in local)/4
    assert eq and all(v=='0' for a,bp,v in eq) and gain==2*loss
    # Order-dependent noise: the two expected products differ despite a positive link both ways.
    drift=[F(3,8),F(7,16)]
    errs=[]
    for s in local:
        errs.append(sum(sg*s[origin]**first*s[1-origin]**second*drift[origin]/2 for origin,first,second,sg in genome))
    out=dict(equilibria=eq,rival_gain=str(gain),interim_expected_shortfall=str(loss),
             by_type=[[str(v) for v in vls] for vls in values],drift_max_abs=str(max(map(abs,errs))))
    (D/'consent.json').write_text(json.dumps(out,indent=2)+'\n');print(out)
if __name__=='__main__':main()
