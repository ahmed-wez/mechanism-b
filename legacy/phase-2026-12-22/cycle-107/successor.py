"""Check which later vintage-specific questions survive the first archive."""
from math import prod
import json
from revision import audit, station, climate, run, add, unit_options, F

def test(select):
    data=station('oxford');ref=climate(data);streams=run()['requests']
    widths=[];cells=[];cases=[];upgrade=0;unresolved=0
    for row,seq in zip(audit()['months'],streams):
        if not row['active']:continue
        m=row['month']
        cuts=tuple(sum(data[y,m][1] for y in range(start,start+30))/30 for start in (1961,1981,1991))
        zero=(0,0,0);pairs={(zero,zero)};actual=(zero,zero)
        for side,y,hit in seq:
            opts=unit_options(cuts,ref[m][1],bool(hit) if side==0 else not hit)
            a=tuple(int(data[y,m][1]>c) for c in cuts)
            def advance(pair,v):
                return (add(pair[0],v),add(pair[1],v) if select(y) else pair[1])
            pairs={advance(p,v) for p in pairs for v in opts}
            actual=advance(actual,a)
        surviving=sorted(s for t,s in pairs if t==actual[0])
        assert actual[1] in surviving
        undecided=[j for j in range(3) if len({s[j] for s in surviving})>1]
        unresolved+=len(undecided)
        upgrade+=(len(surviving)-1).bit_length()
        widths.append((len(pairs)-1).bit_length())
        cells.append(row['states'])
        if undecided:cases.append(dict(month=m,total=actual[0],possible_recent=surviving,
                                        true_recent=actual[1],unresolved=undecided))
    return dict(per_month_expanded_bits=sum(widths),append_bits_if_readings_still_available=upgrade,
                ambiguous_retrospective_queries=unresolved,examples=cases,
                original_joint_bits=(prod(cells)-1).bit_length())
if __name__=='__main__':print(json.dumps({name:test(pred) for name,pred in [('recent',lambda y:y>=2023),('even_years',lambda y:y%2==0)]},indent=2))
