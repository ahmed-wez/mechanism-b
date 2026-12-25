"""Price prospective retention against rival capacity buyers using earlier Oxford cohorts."""
from functools import lru_cache
from itertools import combinations,product
from fractions import Fraction as F
from questions import choose,station,climate,run,add,unit_options
import json
RANKS=(21,24,27,29)
def candidates(streams=None, first_year=2020, rank_rule=choose, calibration=range(1990,2020,6)):
    tar=station('oxford');src=station('heathrow');ref=climate(tar);out=[]
    if streams is None: streams=run()['requests']
    for m,seq in enumerate(streams,1):
        if len(seq)<2:continue
        n=len(seq);idx=[y-first_year for _,y,_ in seq]
        cuts=[sum(tar[y,m][1] for y in range(s,s+30))/30 for s in (1961,1981,1991)]
        base=sorted(tar[y,m][1] for y in range(1961,1991))
        cuts+= [base[k-1] for k in RANKS]
        @lru_cache(None)
        def cells(flags):
            opts={(0,)*7}
            for wet in flags:
                opts={add(a,b) for a in opts for b in unit_options(cuts,ref[m][1],wet)}
            return opts
        def observation(year):
            vals=[tar[year+i,m][1] for i in idx]
            return tuple(v>ref[m][1] for v in vals),tuple(sum(v>c for v in vals) for c in cuts)
        train=[observation(y) for y in calibration]
        test=observation(first_year);jstar=3+RANKS.index(rank_rule(src,m))
        menus=[]
        for k in range(5):
            for extra in combinations(range(3,7),k):
                fields=(0,1,2)+extra
                def project(v):return tuple(v[j] for j in fields)
                width=max((len({project(v) for v in cells(flags)})-1).bit_length()
                          for flags in product((False,True),repeat=n))
                def answers(obs):
                    flags,actual=obs
                    match=[v for v in cells(flags) if project(v)==project(actual)]
                    return [len({v[j] for v in match})==1 for j in range(3,7)]
                scores=[answers(z) for z in train]
                menus.append(dict(extra=[RANKS[j-3] for j in extra],bits=width,
                                  forecast=F(sum(sum(s) for s in scores),20),
                                  known=F(sum(s[jstar-3] for s in scores),5),
                                  hit=answers(test)[jstar-3]))
        out.append(menus)
    return out

def market(out=None):
    if out is None: out=candidates()
    results=[]
    for price,spot in [(F(1,8),F(1)),(F(1,8),F(1,4)),(F(1,8),F(0)),(F(0),F(1))]:
        for mode in ('uncertain','look_ahead','full_menu','legacy'):
            key='known' if mode=='look_ahead' else 'forecast'
            selected=[];gross=0;bits=0;hits=0
            for menus in out:
                base=menus[0]
                def gain(v):return spot*(v[key]-base[key])-price*(v['bits']-base['bits'])
                options={'legacy':[base],'full_menu':menus[-1:],'uncertain':menus,'look_ahead':menus}[mode]
                v=max(options,key=lambda r:(gain(r),-r['bits'],-len(r['extra'])))
                bits+=v['bits']-base['bits'];hits+=v['hit'];gross+=spot*(v[key]-base[key])
                selected.append(v['extra'])
            results.append(dict(bit_rival_bid=price,spot=spot,mode=mode,extra_bits=bits,
                              max_prepayment=gross,opportunity_cost=bits*price,
                              net=gross-bits*price,certified=hits,menu=selected))
    return results
if __name__=='__main__':print(json.dumps(market(),indent=2,default=str))
