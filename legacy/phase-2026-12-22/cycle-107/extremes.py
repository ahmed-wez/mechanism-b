"""Re-evaluate the stored count archive for a later extreme-rainfall question."""
import json
from revision import F, station, climate, run, audit, add, unit_options

def test():
    d=station('oxford');ref=climate(d);out=[]
    for row,seq in zip(audit()['months'],run()['requests']):
        if not row['active']:continue
        m=row['month']
        cuts=[sum(d[y,m][1] for y in range(start,start+30))/30 for start in (1961,1981,1991)]
        extreme=sorted(d[y,m][1] for y in range(1961,1991))[26]
        cs=cuts+[extreme]
        zero=(0,)*4;opts={zero};actual=zero
        for side,y,h in seq:
            o=unit_options(cs,ref[m][1],bool(h) if side==0 else not h)
            opts={add(a,b) for a in opts for b in o}
            actual=add(actual,tuple(int(d[y,m][1]>c) for c in cs))
        possible=sorted({v[3] for v in opts if v[:3]==actual[:3]})
        assert actual[3] in possible
        out.append(dict(month=m,extreme_threshold=str(extreme),actual_removed=actual[3],
              possible_removed=possible,expanded_bits=(len(opts)-1).bit_length()))
    return dict(months=out,ambiguous=sum(len(x['possible_removed'])>1 for x in out),
                expanded_bits=sum(x['expanded_bits'] for x in out))
if __name__=='__main__':print(json.dumps(test(),indent=2))
