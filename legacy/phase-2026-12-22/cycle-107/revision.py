"""Late reserve revisions and exact additional records needed for a delegated audit."""
import json
import sys
from fractions import Fraction as F
from pathlib import Path
from itertools import product

sys.path.insert(0,str(Path(__file__).resolve().parent.parent/'cycle-106'))
from replay import run, station, climate

def add(x,y):
    return tuple(a+b for a,b in zip(x,y))

def unit_options(cuts,median,wet):
    # Candidate lattice 0..409.5 mm. Only points at which a comparison changes matter.
    boundaries=(median,*cuts)
    candidates={0,4095}|{int(10*c)+1 for c in boundaries}
    return {tuple(int(F(x,10)>c) for c in cuts) for x in candidates
            if 0<=x<=4095 and (F(x,10)>median)==wet}

def audit():
    data=station('oxford'); ref=climate(data)
    assert all(0<=v[1]*10<=4095 and (v[1]*10).denominator==1 for v in data.values())
    streams=run()['requests']
    rows=[]
    for m,seq in enumerate(streams,1):
        cuts=tuple(sum(data[y,m][1] for y in range(start,start+30))/30
                   for start in (1961,1981,1991))
        # Store only if more than one sample will be consumed, with attendance known.
        options={(0,0,0)};actual=(0,0,0)
        member_sizes=[]
        for side,y,hit in seq:
            wet=bool(hit) if side==0 else not hit
            possible=unit_options(cuts,ref[m][1],wet)
            member_sizes.append(len(possible))
            options={add(a,b) for a in options for b in possible}
            actual=add(actual,tuple(int(data[y,m][1]>c) for c in cuts))
        ordered=sorted(options)
        bits=(len(ordered)-1).bit_length()
        code=ordered.index(actual)
        remaining=set(range(2020,2026))-{y for _,y,_ in seq}
        def counts(years):
            return tuple(sum(data[y,m][1]>c for y in years) for c in cuts)
        assert add(ordered[code],counts(remaining))==counts(range(2020,2026))
        rows.append(dict(month=m,n=len(seq),hits=sum(r[2] for r in seq),states=len(options),
                         extra_bits=bits if len(seq)>1 else 0,
                         one_by_one_bits=sum((k-1).bit_length() for k in member_sizes) if len(seq)>1 else 0,
                         active=len(seq)>1,base_answers=[len({v[j] for v in options})==1 for j in range(3)],
                         code=code,counts=counts(range(2020,2026))))
    comparisons={}
    for rule,cap in [('tight_or_silent',1),('inherited',2),('loose_or_delegated',3)]:
        comparisons[rule]=dict(assays=sum(min(len(s),cap) for s in streams),
               hits=sum(sum(r[2] for r in s[:cap]) for s in streams),
               strict_breaches=sum(min(len(s),cap)>1 for s in streams))
    return dict(months=rows,allocation=comparisons,
                summaries=dict(bits=sum(r['extra_bits'] for r in rows),
                individual_bits=sum(r['one_by_one_bits'] for r in rows),
                conditional_raw_bits=12*sum(r['n'] for r in rows if r['active']),
                unresolved_without_record=sum(sum(not a for a in r['base_answers']) for r in rows if r['active'])))
if __name__=='__main__':print(json.dumps(audit(),indent=2))
