"""Locate the full founder-frequency interval at high exact-inheritance fidelity."""
from landscape import F,Path,json,np,score,ranges
def main():
    idx=np.arange(4096);safe=idx==972
    x=sum(score(n,8)[0].ravel()*64**(4-n) for n in range(1,5))
    y=sum(score(n,0)[0].ravel()*64**(4-n) for n in range(1,5))
    clean=F(ranges(x,y,safe)[0][1])
    results=[]
    for mu in [F(1,100),F(1,10),F(1,2),F(1)]:
        def mutate(v):
            return 12*(mu.denominator-mu.numerator)*v+mu.numerator*sum(v[idx^(1<<i)] for i in range(12))
        a,b=mutate(x),mutate(y)
        row=ranges(a,b,safe)[0];low=F(row[1]);mid=(low+clean)/2
        # Near this very narrow window exact products can exceed int64.
        weighted=[mid.numerator*int(s)+(mid.denominator-mid.numerator)*int(t) for s,t in zip(a,b)]
        adv=weighted[972]-max(v for i,v in enumerate(weighted) if i!=972)
        den=mid.denominator*12*mu.denominator*4*8*64**4
        clean_pay=[mid.numerator*int(s)+(mid.denominator-mid.numerator)*int(t) for s,t in zip(x,y)]
        # Both founders can choose the most tolerant exposed locus; canonical words suffice
        # to exhibit any private counterexample against every canonical faithful allocation.
        shield=[(16*mu.denominator-mu.numerator)*v+mu.numerator*max(clean_pay[j^(1<<bit)] for bit in range(12))
                for j,v in enumerate(clean_pay)]
        shield_gap=F(shield[972]-max(v for i,v in enumerate(shield) if i!=972),mid.denominator*16*mu.denominator*4*8*64**4)
        results.append(dict(repaired_gap=str(shield_gap),mu=str(mu),lower=str(low),upper=str(clean),width_pp=float(100*(clean-low)),
                            midpoint=str(mid),advantage=str(F(adv,den)),faithful_child=str(1-mu)))
    Path('integrity.json').write_text(json.dumps(results,indent=2)+'\n')
    for r in results:print(r['mu'],r['width_pp'],float(F(r['advantage'])),r['lower'])
if __name__=='__main__':main()
