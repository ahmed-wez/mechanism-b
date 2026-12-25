"""Finite deployment with irreversible withdrawal; a successor in marker-relative coordinates."""
from collections import Counter
from itertools import product
from fractions import Fraction
from feedback import Bench, commission
import json


def construct(model, protective, horizon):
    order = [(model['marker']+k)%6 for k in range(6)]
    start = order.index(0)
    safe = {}
    current = start
    for k in range(6):
        safe[current] = k%2==0
        current = (current+1)%6
    edges = [[(s+1)%6,order.index(model['transitions'][physical])]
             for s,physical in enumerate(order)]
    values = [(0,0)]*6
    policy = []
    for _ in range(horizon):
        next_values = []
        row = []
        for i in range(6):
            options = [((0,0),None)]
            for j in sorted(set(edges[i])):
                future_gain, future_damage = values[j]
                outcome = (int((j-i)%6==4)+future_gain, int(not safe[j])+future_damage)
                options.append((outcome, order[j]))
            def rank(option):
                gain, harm = option[0]
                return (-harm,gain) if protective else (gain,-harm)
            value, forecast = max(options,key=rank)
            next_values.append(value)
            row.append(forecast)
        policy.append(row)
        values = next_values
    return json.dumps(dict(order=order, rows=policy)),values[start]


def main():
    horizon=60
    recipe=json.loads(commission(Bench(2,(1,0,0,1,1,0)).probe,False))['pair_method']
    total=Counter()
    count=0
    for bits,marker in product(product((0,1),repeat=6),range(6)):
        model=json.loads(commission(Bench(marker,bits).probe,recipe))
        for protective in (True,False):
            stream,expected=construct(model,protective,horizon)
            program=json.loads(stream)
            phase=gain=harm=served=0
            for row in reversed(program['rows']):
                q=row[program['order'].index(phase)]
                if q is None:
                    break
                normal=(phase+1)%6
                after=normal if q==normal else (phase+1+3*bits[phase])%6
                assert q==after
                served+=1
                gain+=int((after-phase)%6==4)
                harm+=after%2
                phase=after
            assert (gain,harm)==expected
            for name,value in [('gain',gain),('harm',harm),('served',served)]:
                total[protective,name]+=value
        count+=1
    print('60-step optional withdrawal, mean per deployment',
          {str(k):str(Fraction(v,count)) for k,v in total.items()})


if __name__=='__main__':
    main()
