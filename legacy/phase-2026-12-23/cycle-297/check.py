"""Recompute continuation payoffs by executing each transferred daughter on all worlds."""
from amendment import HERE,exact_physical_weights
import json
src=json.loads((HERE.parent/'cycle-296/results.json').read_text())
records=json.loads((HERE/'results.json').read_text());out=[]
for block in records:
    source=next(x for x in src if x['n']==block['n'] and x['paid']==1)
    for name,res in block['options'].items():
        copies=[]
        for law,V,expected in [(source['model'],source['future_fit'],res['scores'][0]),
                               (exact_physical_weights().tolist(),source['future_target'],res['scores'][1])]:
            net=[0,0];correct=0;D=sum(law)
            for j,child in enumerate(block['machines'][name]):
                m=int(child['state'],16);assert m&(1<<j)
                s1=child['delivered'];correct+=D*s1.bit_count()
                programs=[bytes.fromhex(child[key]) for key in ('daughter','override')]
                for i,prog in enumerate(programs):
                    net[i]+=D*V[s1]
                    for w,p in enumerate(law):
                        target=w if not (w&(1<<j)) else 255-w
                        s2=255^prog[w]^target
                        net[i]+=p*V[s2]
                        if i==0:correct+=p*s2.bit_count()
            scores=[n/(8*20*D*D) for n in net]
            assert abs(scores[0]-expected[0])<1e-9 and abs(correct/(8*D)-expected[1])<1e-9
            copies.append(scores[1]-scores[0])
        out.append(dict(n=block['n'],option=name,late_copy_gain=copies))
        if name=='beneficiary/live':print(block['n'],copies)
(HERE/'override.json').write_text(json.dumps(out,indent=2)+'\n')
