"""Independent physical replay, drift falsification and cumulative consequence accounting."""
from fractions import Fraction as F
from itertools import product
from math import comb
from pathlib import Path
import json
from assay import fixtures,step,replay
def run():
    frontier=json.loads(Path('frontier.json').read_text())['False']
    results={}
    for cap,mode in product((3,6),('one','two')):
        image=json.loads(Path(f'policy-{cap}-{mode}.json').read_bytes())
        data={}
        for shift in ('stable','reset','replacement'):
            counts=[0]*5
            for bits in product(range(2),repeat=8):
                o,o2,d1,u1,v1,d2,u2,v2=bits
                if shift!='replacement' and o!=o2:continue
                w=(7 if d1==u1 else 1)*(3 if d1==v1 else 1)*(7 if d2==u2 else 1)*(3 if d2==v2 else 1)
                node=image['tree'][str(2*u1+v1)];state=0;p=o;phase=0;ops=0;fallback=0
                while node[0]!='send':
                    op,subs=node
                    if op=='next':
                        y=2*u2+v2;phase=1
                        if shift!='stable':p=o2;state=0
                    elif op==4:ops+=1;state=0;y=2
                    else:
                        assert op!=2 or not phase
                        assert op!=3 or phase
                        state,y=step(fixtures[p],state,[0,1,d1,d2][op]);ops+=1
                    if str(y) not in subs:
                        fallback=1;break
                    node=subs[str(y)]
                assert ops<=cap
                h=u1^u2
                # On an impossible response the controller waits for remaining public
                # amendments and sends the corresponding beneficiary action through a
                # diagonal profile when available. Two-bit profile always includes it.
                if fallback:
                    assert [h,h] in image['profiles']
                    profile=[h,h]
                else:
                    profile=image['profiles'][node[1]]
                for r,mass in enumerate((7,1)):
                    scale=w*mass;a=profile[r];target=(v1^v2) if r else (d1^d2)
                    for i,k in enumerate((1,a==target,a==h,ops,fallback)):
                        counts[i]+=scale*k
            vals=[str(F(z,counts[0])) for z in counts[1:]]
            if shift=='stable':
                rec=frontier[cap][mode];assert vals[:3]==[rec['owner'],rec['fidelity'],rec['ops']]
            data[shift]=vals
        results[f'{cap}-{mode}']=data
    assays=json.loads(Path('assays.json').read_bytes());single=assays['A_2_0_1']['tree']
    repaired=0;maxops=0
    for p,q,a,b in product(range(2),repeat=4):
        da,oa=replay(single,p,a);db,ob=replay(single,q,b)
        assert da^db==a^b
        repaired+=len(oa)+len(ob);maxops=max(maxops,len(oa)+len(ob))
    results['replacement_repair']=[str(F(repaired,16)),maxops]
    # Keep a physical/scientific case fixed over eight new legitimate amendments;
    # task requests are still independent. Test executions conditional on case.
    fail=[]
    for bits in product(range(2),repeat=6):
        d,u,v,e,a,b=bits
        w=(7 if d==u else 1)*(3 if d==v else 1)*(7 if e==a else 1)*(3 if e==b else 1)
        h=u^a
        risk=F(7*((d^e)!=h)+((v^b)!=h),8)
        fail.append((F(w,4096),risk))
    mean=sum(w*r for w,r in fail)
    probs=[sum(w*comb(8,k)*r**k*(1-r)**(8-k) for w,r in fail) for k in range(9)]
    assert sum(probs)==1 and mean==F(251,1024)
    results['eight_services']=dict(mean=str(8*mean),persistent_all=str(probs[-1]),fresh_all=str(mean**8),
                                    persistent_distribution=list(map(str,probs)))
    Path('audit.json').write_text(json.dumps(results,indent=2));print(results)
if __name__=='__main__':run()
