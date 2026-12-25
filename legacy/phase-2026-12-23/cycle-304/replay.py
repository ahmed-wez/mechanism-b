"""Independent service scoring on the physical generator, using serialized actions."""
from science import HERE,panels,exact_physical_weights
import json
from fractions import Fraction
q=exact_physical_weights()
def score(rule,pair):
    s=p=0
    for act,ids in zip(rule,panels):
        for iw in ids.tolist():
            correct=127 ^ act ^ (iw>>1) ^ (127 if iw%2 else 0)
            s+=int(q[iw])*correct.bit_count()
            p+=int(q[iw])*int(correct&pair==pair)
    return [float(Fraction(s,7*56*int(sum(q)))),float(Fraction(p,56*int(sum(q))))]
stored=json.loads((HERE/'checked.json').read_text())
rules=json.loads((HERE.parent/'cycle-303/results.json').read_text())
out=[]
for r,t in zip(stored,rules):
    frac=r['mix_first']
    left=score(r['first'],r['pair']);right=score(r['second'],r['pair'])
    out.append(dict(n=t['n'],mixed=[frac*a+(1-frac)*b for a,b in zip(left,right)],
                    beneficiary=score(t['tables']['beneficiary'],r['pair']),private=score(t['tables']['private'],r['pair'])))
print(out)
(HERE/'deployment.json').write_text(json.dumps(out,indent=2)+'\n')
