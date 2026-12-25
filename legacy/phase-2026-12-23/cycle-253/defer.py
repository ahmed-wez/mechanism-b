"""Compile experiments with a deadline before the comparison to be studied is known."""
import json
import sys
from functools import lru_cache
from itertools import combinations
from pathlib import Path
import numpy as np

root=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(root/'cycle-170'))
sys.path.insert(0,str(root/'cycle-247'))
from organism import Scientist, commission
from access import physical_law

questions=list(combinations(range(8),2))

def compile_tree(weights,late):
    # For a full two-read window the trivial direct assay is an independent
    # upper bound; the DP below studies genuinely constrained zero/one windows.
    @lru_cache(None)
    def visit(mask,answer):
        states=tuple(w for w in weights if w&mask==answer)
        mass=sum(weights[w] for w in states)
        if not mass:return (0.,None)
        vectors=[tuple((w>>i)&1 for w in states) for i in range(8)]
        options={tuple([v]*len(states)):('constant',v) for v in (0,1)}
        if late:
            for i,vec in enumerate(vectors):
                for flip in (0,1):
                    options.setdefault(tuple(t^flip for t in vec),('read',i,flip))
        rules=[options.get(tuple(x^y for x,y in zip(vectors[a],vectors[b]))) for a,b in questions]
        valid=all(r is not None for r in rules)
        best=(sum(r[0]=='read' for r in rules)/len(rules),rules) if valid else (float('inf'),None)
        for i in range(8):
            bit=1<<i
            if mask&bit:continue
            right=sum(weights[w] for w in states if w&bit)/mass
            if right==0 or right==1:continue
            value=1+(1-right)*visit(mask|bit,answer)[0]+right*visit(mask|bit,answer|bit)[0]
            if value<best[0]-1e-12:best=(value,i)
        assert best[1] is not None
        return best
    return visit

def replay(tree,law,window):
    early=late=err=abstain=direct_reads=0.;worst=0
    for w,weight in law.items():
        mask=ans=0
        while isinstance((node:=tree(mask,ans)[1]),int):
            mask|=1<<node;ans=w&mask
        assert node is not None
        e=0
        for (a,b),rule in zip(questions,node):
            missing=sum(not (mask & (1<<j)) for j in (a,b))
            if missing>window:abstain+=weight/28
            else:direct_reads+=weight*missing/28
            observed=rule[1] if rule[0]=='constant' else ((w>>rule[1])&1)^rule[2]
            e+=observed!=(((w>>a)^(w>>b))&1)
            late+=weight*(rule[0]=='read')/28
        early+=weight*mask.bit_count();err+=weight*e/28;worst=max(worst,e)
    return dict(early=early,late=late,total=early+late,error=err,worst_failed_requests=worst,certified_abstention=abstain,certified_total_reads=early+direct_reads)

def run():
    a=Scientist();commission(a,0,17001);a,_=a.build();commission(a,1,17002)
    z=sum(a.archive.values())
    learned={int(w):v/z for w,v in a.archive.items()}
    actual={w:float(p) for w,p in enumerate(physical_law()) if p>0}
    # Full support represents an exact guarantee against unseen mechanisms.
    full={w:1/256 for w in range(256)}
    out=dict(learned_states=len(learned),actual_states=len(actual),
             unseen_probability=sum(p for w,p in actual.items() if w not in learned))
    for name,law in [('learned',learned),('oracle_support',actual),('full',full)]:
        for window in (0,1):
            tree=compile_tree(law,window)
            own=replay(tree,law,window)
            assert abs(own['total']-tree(0,0)[0])<1e-9 and own['error']==0
            out[f'{name}_{window}']=dict(training=own,deployment=replay(tree,actual,window))
    return out
if __name__=='__main__':print(json.dumps(run(),indent=2))
