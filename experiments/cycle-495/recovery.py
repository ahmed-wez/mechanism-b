"""Synthesize recovery after a lossy live handoff. Costs are in integer half-units."""
from collections import Counter
from fractions import Fraction
from heapq import heappop, heappush
from itertools import product, count
import json
from pathlib import Path
import sys

root=Path(__file__).resolve().parent
sys.path.insert(0,str(root.parent/'cycle-431'))
from pilot import Bench, commission

def paths(start, edges):
    serial=count()
    q=[(0,next(serial),start,'')]
    best={}
    while q:
        c,_,state,word=heappop(q)
        if state in best:
            continue
        best[state]=(c,word)
        for op,dest,dc in edges(state):
            if dest not in best:
                heappush(q,(c+dc,next(serial),dest,word+op))
    return best

def solve(step,mark,orig,goal,penalty):
    def moves(pair):
        for op in 'ab':
            dest=tuple(step(s,op) for s in pair)
            yield op,dest,sum(1+penalty*(t%2) for t in dest)
    options=[]
    for pair,(c,word) in paths(orig,moves).items():
        if pair[0]==pair[1]:
            if goal=='current':
                options.append((c,word,'',''))
            continue
        if (pair[0]==mark)==(pair[1]==mark):
            continue
        tails=[(0,''),(0,'')]
        if goal=='restore':
            tails=[paths((s,),moves)[(initial,)] for s,initial in zip(pair,orig)]
        options.append((c+2+sum(t[0] for t in tails),word+'?',tails[0][1],tails[1][1]))
    return min(options)

def main():
    method=json.loads(commission(Bench(2,(1,0,0,1,1,0)).probe,False))['pair_method']
    totals=Counter()
    cases=[]
    fit=Counter()
    for bits in product(range(2),repeat=6):
        for marker in range(6):
            stand=Bench(marker,bits)
            model=json.loads(commission(stand.probe,method))
            fit.update(dict(queries=stand.queries,moves=stand.moves))
            def fitted(s,op):
                return (s+1)%6 if op=='a' else model['transitions'][s]
            def physical(s,op):
                return (s+1+3*(op=='b')*bits[s])%6
            for residue in range(3):
                orig=(residue,residue+3)
                row=dict(bits=''.join(map(str,bits)),marker=marker,residue=residue)
                for goal in ('current','origin','restore'):
                    for penalty in (0,1):
                        c,w,*tails=solve(fitted,model['marker'],orig,goal,penalty)
                        ends=[]; observations=[]; costs=[]
                        for j,s in enumerate(orig):
                            obs=None; cost=0
                            predicted=list(orig)
                            todo=list(w)
                            while todo:
                                op=todo.pop(0)
                                if op=='?':
                                    obs=s==marker
                                    branch,=[k for k,t in enumerate(predicted) if (t==model['marker'])==obs]
                                    todo.extend(tails[branch])
                                    cost+=1
                                else:
                                    s=physical(s,op)
                                    predicted=[fitted(t,op) for t in predicted]
                                    cost+=1+penalty*(s%2)
                            ends.append(s); costs.append(cost); observations.append(obs)
                        assert sum(costs)==c
                        assert ends[0]==ends[1] or observations[0]!=observations[1]
                        if goal!='current':
                            assert observations[0]!=observations[1]
                        if goal=='restore':
                            assert tuple(ends)==orig
                        row[f'{goal}{penalty}']=[c,w,*tails]
                for goal in ('current','origin','restore'):
                    totals[goal+'_cost2']+=row[goal+'0'][0]
                    totals[goal+'_penalized2']+=row[goal+'1'][0]
                totals['merge_selected']+=('?' not in row['current0'][1])
                totals['current_strictly_cheaper_than_origin']+=row['current0'][0]<row['origin0'][0]
                totals['origin_strictly_cheaper_than_restore']+=row['origin0'][0]<row['restore0'][0]
                cases.append(row)
    (root/'policies.json').write_text(json.dumps(cases,separators=(',',':'))+'\n')
    result=dict(cases=len(cases),commission=dict(fit),totals=dict(totals),
                mean={k:str(Fraction(v,2*len(cases))) for k,v in totals.items()
                      if k.endswith('2')})
    (root/'results.json').write_text(json.dumps(result,indent=2)+'\n')
    print(result)
if __name__=='__main__':
    main()
