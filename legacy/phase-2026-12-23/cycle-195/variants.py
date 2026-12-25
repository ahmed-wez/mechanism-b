"""Relearn all port-renamed instruments; test scientific outputs and selective withholding."""
from experiment import build,src,Path,json,inventory
from disclosure import distribution
from collections import defaultdict,Counter
from fractions import Fraction as F
from itertools import permutations,combinations
from pipeline import transfer,equivalent
from migration import combine,machine
def main():
    source=json.loads((src/'parent.json').read_text())
    rows=[]
    for pi in permutations(range(4)):
        target=[[r[a] for a in pi] for r in source[0]],source[1]
        fit,work=transfer(source,target)
        assert equivalent(target,fit)
        m=build(combine([machine('H'),source,fit]),[0,1,2,3,'pros','retro'],False)
        tr,out=m;pairs=inventory(m);mass=distribution(m);den=sum(mass.values())
        leak=all(out[s][6]==y for s,y in pairs)
        zero=[];full=None
        for n in range(5):
            for cols in combinations(range(4,8),n):
                bins=defaultdict(lambda:[0,0])
                for (s,y),w in mass.items():
                    h=out[s][0];bins[h,tuple(out[s][k] for k in cols)][int(y!=h)]+=w
                g=F(sum(max(b-a,0) for a,b in bins.values()),den)
                if not g:zero.append(cols)
                if n==4:full=g
        rows.append(dict(wiring=pi,technical_target_on_port=leak,fit_cost=work['total'],gain=str(full),
                         longest_zero_gain_subsets=[c for c in zero if len(c)==max(map(len,zero))]))
    print(Counter(r['gain'] for r in rows))
    print('direct bit',sum(r['technical_target_on_port'] for r in rows))
    print(next(r for r in rows if tuple(r['wiring'])==(1,3,0,2)))
    Path('variants.json').write_text(json.dumps(rows,indent=2)+'\n')
if __name__=='__main__':main()
