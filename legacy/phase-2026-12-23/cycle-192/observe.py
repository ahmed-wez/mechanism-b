"""Enumerate optimal first actions and best private continuation under a finite audit."""
from functools import lru_cache
from pathlib import Path
from itertools import product
from collections import defaultdict
import sys,json
BASE=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(BASE/'cycle-188'))
from reachability import masks,step
from agenda import evaluate

def investigator(tables,available):
    @lru_cache(None)
    def moves(state):
        pos,lost,qs,b=state
        ts=[i for i in range(8) if pos>>i&1];js=[j for j in range(3) if qs>>j&1]
        out={}
        # Most permissive terminal baseline: observe the final instrument symbol before guessing both answers.
        bins=defaultdict(lambda:defaultdict(int))
        for t,j,z in product(ts,js,range(8)):
            bad=lost>>t&1;sym=tables[t][z] if bad else z
            bins[bad,sym,j][t,z>>j&1]+=1
        decisions={','.join(map(str,k)):max(v,key=v.get) for k,v in bins.items()}
        stop=(sum(max(v.values()) for v in bins.values()),0,lost.bit_count()*len(js))
        out[('finish',0)]=(stop,{},('deferred',decisions))
        actions=[(mode,a,p) for mode,p in [('contact',1),('optical',2)] if p<=b for a in masks(8)]
        if b and available and len(js)>1:actions.extend(('ask',j,1) for j in js)
        for mode,a,p in actions:
            if mode=='ask':
                groups={1:(pos,lost,1<<a,b-p),0:(pos,lost,qs^(1<<a),b-p)}
            else:
                groups={}
                for t in ts:
                    o,l=step(t,(t+2)%8,lost>>t&1,(mode,a),True)
                    pp,ll,_,_=groups.get(o,(0,0,qs,b-p))
                    groups[o]=pp|1<<t,ll|l<<t,qs,b-p
            out[mode,a]=((0,p*len(ts)*len(js),0),groups,None)
        return out
    def rank(v,protect):
        r,w,h=v
        return (-h,r,-w) if protect else (r,-w,-h)
    @lru_cache(None)
    def plan(state,k):
        # k=-1 means a protective scientist throughout, 0 means complete private discretion.
        eligible=None if k<=0 else plan(state,-1)[2]
        best=None;roots=[];winner=None;values={}
        for op,(direct,sub,leaf) in moves(state).items():
            if eligible is not None and op not in eligible:continue
            stats=list(direct);branch={}
            for obs,child in sub.items():
                v,tree,_,_=plan(child,max(0,k-1) if k>=0 else -1)
                stats=[a+b for a,b in zip(stats,v)];branch[obs]=tree
            v=tuple(stats);values[op]=v;key=rank(v,k==-1)
            if best is None or key>best:
                best=key;winner=(v,leaf or (*op,branch));roots=[op]
            elif key==best:roots.append(op)
        return (*winner,tuple(roots),values)
    plan.moves=moves
    return plan
def main():
    tabs=json.loads((BASE/'cycle-188/learning.json').read_text())['tables']
    allrows={}
    for name,available,agendas in [('no_preview',False,[7]),('paid_inquiry',True,[7]),('informed',False,[1,2,4])]:
        plan=investigator(tabs,available);rows=[]
        for k in [-1,0,1,2,3,4]:
            total=[0]*4;roots=[];trees=[]
            for qs in agendas:
                v,tree,rr,values=plan((255,0,qs,4),k)
                labels=[j for j in range(3) if qs>>j&1]
                replay=evaluate(tree,tabs,labels)
                assert [replay[0],replay[1],replay[2]]==[v[0],8*v[1],8*v[2]]
                total=[a+b for a,b in zip(total,replay)]
                roots.append(rr);trees.append(tree)
            rows.append(dict(depth=k,totals=total,roots=roots,trees=trees))
        print(name,[(r['depth'],r['totals'][:3]) for r in rows])
        print('roots H vs P', [[sorted(set(a for a,b in rr)) for rr in r['roots']] for r in rows[:2]])
        allrows[name]=rows
    Path('observations.json').write_text(json.dumps(allrows,separators=(',',':'))+'\n')
if __name__=='__main__':main()
