"""Population consequences of inheriting evidence versus inheriting an assay."""
import json
from fractions import Fraction
from math import ceil, comb, log, log1p, prod
from pathlib import Path

from scipy.stats import binom

HERE = Path(__file__).resolve().parent
laws = json.loads((HERE.parent / 'cycle-122/results.json').read_text())['probabilities']
site = max(range(len(laws['fit'])), key=lambda i: abs(laws['fit'][i][0] - laws['fit'][i][1]))
a, b = laws['fit'][site]
cut = log((1-b)/(1-a)) / log(a*(1-b)/(b*(1-a)))


def miss(n, positive):
    return float(binom.cdf(ceil(n*cut)-1, n, positive))


def exponent(positive):
    if positive <= cut:
        return 0
    return cut*log(cut/positive)+(1-cut)*log((1-cut)/(1-positive))


def horizon(speed, steps, positive):
    parents = 1.
    losses = reads = shared_reads = 0.
    log_clean = [0., 0.]
    for t in range(1, steps+1):
        n = ceil(speed*t)
        p = miss(n, positive)
        losses += parents*p
        reads += parents*n
        shared_reads += n
        log_clean[0] += 2**(t-1)*log1p(-p)
        log_clean[1] += log1p(-p)
        parents *= 2-p
    return dict(expected_losses=losses, expected_population_fraction_of_safe_control=parents/2**steps,
                expected_individual_reads=reads, shared_reads=shared_reads,
                log_probability_zero_losses=log_clean)


def audit():
    # Exact likelihood comparisons and exhaustive count transitions; includes
    # dependence of later census sizes on earlier losses.
    u, v = [Fraction(x).limit_denominator(130) for x in (a,b)]
    pos = Fraction(laws['base'][site][0])
    probs = []
    for n in range(1,5):
        p = sum(comb(n,j)*pos**j*(1-pos)**(n-j) for j in range(n+1)
                if u**j*(1-u)**(n-j) < v**j*(1-v)**(n-j))
        assert abs(float(p)-miss(n,float(pos))) < 1e-14
        probs.append(p)
    for shared in (False,True):
        state = {(1,0):Fraction(1)}
        for p in probs:
            following = {}
            for (z,h), weight in state.items():
                terms = [(0,1-p),(z,p)] if shared else [
                    (i,comb(z,i)*p**i*(1-p)**(z-i)) for i in range(z+1)]
                for i, prob in terms:
                    key = (2*z-i,h+i)
                    following[key] = following.get(key,0)+weight*prob
            state = following
        assert sum(state.values()) == 1
        assert sum(w*z for (z,h),w in state.items()) == prod(2-p for p in probs)
        assert sum(w for (z,h),w in state.items() if h==0) == prod(
            (1-p)**(1 if shared else 2**i) for i,p in enumerate(probs))
        assert abs(float(sum(w*h for (z,h),w in state.items()))-
                   horizon(1,4,float(pos))['expected_losses']) < 1e-13


if __name__ == '__main__':
    audit()
    result = {'site':site,'threshold':cut,'fit':[a,b],'contexts':{}}
    for name in ('base','curved','reversed'):
        x,y = laws[name][site]
        c = exponent(x)
        result['contexts'][name] = dict(positive=[x,y],miss_exponent=c,
            critical_speed=log(2)/c if c else None,
            errors_at_64=[miss(64,x),1-miss(64,y)])
    x = laws['base'][site][0]
    result['base_at_50'] = {s:horizon(s,50,x) for s in (1,2,3)}
    (HERE/'results.json').write_text(json.dumps(result,indent=2)+'\n')
