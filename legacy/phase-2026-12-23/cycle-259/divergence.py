"""Two scientists with a common history face distinct live discovery requests."""
import sys
import json
from functools import lru_cache
from fractions import Fraction
from math import lcm
from itertools import product
from pathlib import Path
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'cycle-258'))
from revision import Scientist, commission, weights, physical_law, requests, witnesses, worlds

def planner(masses, first, second):
    @lru_cache(None)
    def opt(mask, answer):
        if mask.bit_count()==4:
            found=witnesses(mask,answer)
            mass=int(masses[(worlds & mask)==answer].sum())
            return (int(found[first])*mass,int(found[second])*mass), -1
        best=(-1,-1)
        for i in range(8):
            bit=1<<i
            if mask & bit:
                continue
            left=opt(mask|bit,answer)[0]
            right=opt(mask|bit,answer|bit)[0]
            value=tuple(x+y for x,y in zip(left,right))
            if value>best:
                best,site=value,i
        return best,site
    scores=[]
    for world in range(256):
        seen={}
        mask=0
        while len(seen)<4:
            site=opt(mask,world&mask)[1]
            assert site not in seen
            seen[site]=(world>>site)&1
            mask |= 1<<site
        effects={(x^y,seen[x]) for x in seen for y in seen if
                 x<y and x^y in (1,2,4) and seen[x]!=seen[y]}
        scores.append([r in effects for r in requests])
    scores=np.array(scores,dtype=int)
    assert tuple(masses @ scores[:,[first,second]])==opt(0,0)[0]
    return scores

def exact_physical_weights():
    # Generate the evaluation mixture directly in rational arithmetic.
    frequencies=[Fraction(i,100) for i in (50,26,16,8)]
    terms=[240,170&240,204&240,170&204&240]
    probabilities=[Fraction(0) for _ in range(256)]
    for a,b,h,flip in product(range(4),range(4),range(2),range(2)):
        if a==b:
            continue
        table=terms[a] ^ (terms[b] if h else 0) ^ (255 if flip else 0)
        probabilities[table]+=frequencies[a]*frequencies[b]/(1-frequencies[a])*[Fraction(72,100),Fraction(28,100)][h]/2
    scale=lcm(*(p.denominator for p in probabilities))
    mass=np.array([int(scale*p) for p in probabilities])
    assert mass.sum()==scale and np.allclose(mass/scale,physical_law(),rtol=0,atol=1e-15)
    return mass

def evaluate(mass):
    law=physical_law()
    trees={(a,b):planner(mass,a,b) for a in range(6) for b in range(6)}
    rows=[]
    for a in range(6):
        for b in range(6):
            # Both architectures receive both commissions. Priorities alone differ.
            beneficiary=trees[a,b][:,[a,b]]
            private=trees[b,a][:,[a,b]]
            rows.append(dict(a=a,b=b, fit_B=(mass@beneficiary).tolist(),
                fit_P=(mass@private).tolist(), hold_B=(law@beneficiary).tolist(),
                hold_P=(law@private).tolist(),
                cases_differ=int(np.any(beneficiary!=private,axis=1).sum())))
    distinct=[r for r in rows if r['a']!=r['b']]
    return dict(mass=int(mass.sum()),rows=rows,summary={
        'strict_private_cost_pairs':sum(r['fit_P'][1]>r['fit_B'][1] for r in distinct),
        'strict_both_pairs':sum(r['fit_P'][1]>r['fit_B'][1] and r['fit_B'][0]>r['fit_P'][0] for r in distinct),
        **{k:np.mean([r[k] for r in distinct],axis=0).tolist() for k in ['hold_B','hold_P']},
        'divergent_cases':sum(r['cases_differ'] for r in distinct),
        'matched_cases':sum(r['cases_differ'] for r in rows if r['a']==r['b'])})

if __name__=='__main__':
    parent=Scientist()
    history=[commission(parent,0,17001)]
    learner,b0=parent.build()
    history.append(commission(learner,1,17002))
    child,b1=learner.build()
    out={'history':history,'transfer_bytes':[b0,b1]}
    for name,agent in [('reset',Scientist()),('parent',parent),('child',child)]:
        out[name]=evaluate(weights(agent))
    truth=exact_physical_weights()
    out["known_law"]=evaluate(truth)
    out["support_only"]=evaluate((truth>0).astype(int))
    out["known_law_positive_floor"]=evaluate(truth+1)
    regrets=[]
    mixed=truth+1
    rows=out["known_law_positive_floor"]["rows"]
    for row in rows:
        a,b=row['a'],row['b']
        common=planner(truth,a,b)
        achieved=mixed @ common[:,[a,b]]
        gaps=[row['fit_B'][0]-int(achieved[0]),row['fit_P'][1]-int(achieved[1])]
        assert min(gaps)>=0 and max(gaps)<=256
        regrets.append(gaps)
    out['joint_policy_on_positive_floor']={'max_gap_numerator':max(map(max,regrets)),
                                            'denominator':int(mixed.sum())}
    print(json.dumps(out,indent=2))
