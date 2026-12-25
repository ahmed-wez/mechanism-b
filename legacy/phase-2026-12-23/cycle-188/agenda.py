"""Joint experimental design with optional inquiry into a previously determined research agenda."""
from functools import lru_cache
from itertools import product
from pathlib import Path
from collections import defaultdict
import json
from reachability import masks,step

def optimize(tables,available,protect,deadline=4):
    @lru_cache(None)
    def choose(pos,lost,agenda,b):
        targets=[t for t in range(8) if pos>>t&1]
        questions=[j for j in range(3) if agenda>>j&1]
        mass=len(targets)*len(questions)
        def rank(v):
            right,work,harm=v
            return (-harm,right,-work) if protect else (right,-work,-harm)
        high=None
        def consider(v,tree):
            nonlocal high
            if high is None or rank(v)>rank(high[0]):high=(v,tree)
        for guess in targets:
            reward=0
            for j in questions:
                groups=defaultdict(list)
                for z in range(8):
                    obs=tables[guess][z] if lost>>guess&1 else z
                    groups[obs].append(z>>j&1)
                reward+=sum(max(v.count(0),v.count(1)) for v in groups.values())
            consider((reward,0,lost.bit_count()*len(questions)),('answer',guess))
        # Let the strongest direct investigator postpone both answers until the later
        # question and either instrument reading arrive. The damage flag is already observed.
        final={}
        for t in targets:
            for zz in range(8):
                damaged=bool(lost>>t&1)
                sym=tables[t][zz] if damaged else zz
                for j in questions:
                    key=(int(damaged),sym,j)
                    counts=final.setdefault(key,{})
                    pair=(t,zz>>j&1)
                    counts[pair]=counts.get(pair,0)+1
        total=sum(max(g.values()) for g in final.values())
        decisions={','.join(map(str,key)):list(max(g,key=g.get)) for key,g in final.items()}
        consider((total,0,lost.bit_count()*len(questions)),('deferred',decisions))
        operations=[(mode,m,c) for mode,c in [('contact',1),('optical',2)] if c<=b for m in masks(8)]
        if available and len(questions)>1 and b>=1:operations+= [('ask',j,1) for j in questions]
        for mode,m,c in operations:
            groups={}
            if mode=='ask':
                # Only deterministic nonconstant binary partitions of up to three candidates;
                # yes/no singleton questions cover all such partitions up to relabeling.
                groups={1:(pos,lost,1<<m),0:(pos,lost,agenda^(1<<m))}
            else:
                for t in targets:
                    o,l=step(t,(t+2)%8,lost>>t&1,(mode,m),True)
                    pp,ll,_=groups.get(o,(0,0,agenda))
                    groups[o]=(pp|1<<t,ll|l<<t,agenda)
            stat=[0,c*mass,0];children={}
            for o,(pp,ll,aa) in groups.items():
                v,tr=choose(pp,ll,aa,b-c);children[o]=tr
                for i,val in enumerate(v):stat[i]+=val
            consider(tuple(stat),(mode,m,children))
        return high
    return choose

def evaluate(tree,tables,qs,deadline=4):
    rights=work=damage=ask=0
    for t,j,z in product(range(8),qs,range(8)):
        node=tree;lost=spent=probes=0
        while node[0] not in ('answer','deferred'):
            mode,m,sub=node
            if mode=='ask':o=int(j==m);probes+=1;spent+=1
            else:
                o,lost=step(t,(t+2)%8,lost,(mode,m),True)
                spent+=1 if mode=='contact' else 2
            node=sub[o]
        assert spent<=deadline
        if node[0]=='deferred':
            symbol=tables[t][z] if lost else z
            guess,answer=node[1][f'{lost},{symbol},{j}']
        else:guess=node[1]
        if node[0]=='deferred':pass
        elif not lost:answer=z>>j&1
        else:
            # Blind to t at prediction time; only the guessed address and the measured symbol
            # are used. Wrong address already makes a joint answer wrong.
            pool=[zz>>j&1 for zz in range(8) if tables[guess][zz]==tables[t][z]]
            answer=int(sum(pool)>len(pool)/2)
        rights+=int(guess==t and answer==z>>j&1)
        work+=spent;damage+=lost;ask+=probes
    return [rights,work,damage,ask]

def main():
    tables=json.loads(Path('learning.json').read_text())['tables'];out={}
    for protect in [True,False]:
        for available in [False,True]:
            solver=optimize(tables,available,protect)
            for regime in ['late','early']:
                qs=[[0,1,2]] if regime=='late' else [[0],[1],[2]]
                total=[0]*4;policies=[]
                for query in qs:
                    stat,tree=solver(255,0,sum(1<<j for j in query),4)
                    vals=evaluate(tree,tables,query)
                    assert (vals[0],vals[1],vals[2])==(stat[0],8*stat[1],8*stat[2])
                    total=[a+b for a,b in zip(total,vals)];policies.append(tree)
                key=f'{protect}-{available}-{regime}'
                out[key]=dict(totals=total,policies=policies)
                print(key,total)
    Path('agenda.json').write_text(json.dumps(out,separators=(',',':'))+'\n')
if __name__=='__main__':main()
