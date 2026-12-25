"""Compile exact hereditary optima over fixed-depth adaptive scientific procedures."""
import sys,json,itertools
from pathlib import Path
from functools import lru_cache
import numpy as np
base=Path(__file__).resolve().parent
sys.path.insert(0,str(base.parent/'cycle-373'))
from frontier import exact_physical_weights,Scientist,commission,weights,TABLES

def make(law):
    ix=np.flatnonzero(law);bits=TABLES[ix];mass=law[ix]
    # For each observation path: clean indicator and 8 times sum of the three
    # reachable probabilities after re-drawing one of its probe instructions.
    @lru_cache(None)
    def reach(history):
        if not history:return np.ones(len(ix),dtype=int),np.zeros(len(ix),dtype=int)
        clean,modified=reach(history[:-1])
        site,value=divmod(history[-1],2)
        keep=bits[:,site]==value
        return clean*keep,modified*keep+clean*np.sum(bits==value,axis=1)
    levels=[[()]]
    for _ in range(3):
        levels.append(sorted({tuple(sorted((*p,i))) for p in levels[-1] for i in range(16)}))
    indexes=[{s:k for k,s in enumerate(level)} for level in levels]
    step=[np.array([[indexes[d+1][tuple(sorted((*p,i)))] for i in range(16)] for p in levels[d]]).reshape(-1,8,2) for d in range(3)]
    fresh,mut=map(np.array,zip(*(reach(p) for p in levels[3])))
    return bits,mass,fresh,mut,step

def optimize(cached,pair):
    bits,mass,fresh,mut,step=cached
    u=np.column_stack((np.zeros(len(bits),int),bits[:,::2]))
    v=u-np.column_stack((np.zeros(len(bits),int),bits[:,pair]))
    def outcomes(reward):
        clean=(fresh*mass)@reward
        mutant=440*clean+5*((mut*mass)@reward)+8*clean.sum(1,keepdims=True)
        return clean,mutant
    cu,mu=outcomes(u);cv,mv=outcomes(v)
    data=np.stack((cu,mu,cv,mv,mv[:,[0,2,1,3,4]]),axis=2)
    def choose(opts,rank):
        keys=tuple(sign*opts[:,:,i] for i,sign in reversed(rank))
        idx=np.lexsort(keys,axis=1)[:,-1]
        return opts[np.arange(len(idx)),idx],idx
    result={}
    for name,rank in [('friendly',[(0,1),(1,1),(3,1)]),('adverse',[(0,1),(1,1),(3,-1)]),
                      ('protect',[(2,1),(3,1),(1,1)]),('mutation_first',[(1,1),(0,1),(3,1)]),
                      ('elite_clean',[(0,1),(1,1),(2,1),(3,1)]),('clean_friendly',[(0,1),(2,1),(3,1)])]:
        val,act=choose(data,rank)
        layers=[act]
        for child in reversed(step):
            val,act=choose(val[child[:,:,0]]+val[child[:,:,1]],rank)
            layers.insert(0,act)
        genome=[0]*15
        def emit(d,k,node):
            genome[node]=site=int(layers[d][k])
            if d<3:
                for b in range(2):emit(d+1,step[d][k,site,b],2*node+1+b)
        emit(0,0,0)
        result[name]=dict(scores=val[0].tolist(),genome=genome)
    return result

if __name__=='__main__':
    s=Scientist();commission(s,0,17001);s,_=s.build();commission(s,1,17002);s,_=s.build()
    rows=[]
    for label,law in [('physical',exact_physical_weights()),('learned',weights(s))]:
        cached=make(law)
        for pair in itertools.permutations((1,3,5,7)):
            rows.append(dict(law=label,mass=int(law.sum()),pair=pair,policies=optimize(cached,pair)))
    print(json.dumps(rows,indent=1))
