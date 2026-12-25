"""World-by-world execution and every single-locus copy outcome."""
from robust import base,TABLES,Scientist,commission,weights,exact_physical_weights
import numpy as np,json

def variants(genome):
    gs=[genome]; ws=[0]
    for i in range(15):
        n=8 if i<7 else 5
        for allele in range(n):
            child=genome.copy(); child[i]=allele
            gs.append(child);ws.append(40//n)
    return np.array(gs),np.array(ws)

def execute(genome,law,pair):
    gs,ws=variants(genome); assert ws.sum()==600
    nodes=np.zeros((len(gs),256),dtype=int); rows=np.arange(len(gs))[:,None];w=np.arange(256)[None,:]
    for _ in range(3):nodes=2*nodes+1+((w>>gs[rows,nodes])&1)
    a=gs[rows,nodes]
    reward=np.where(a==0,0,(w>>np.maximum(2*(a-1),0))&1)
    harm=np.where(a==0,0,(w>>np.array([0,*pair])[a])&1)
    u=reward@law;v=(reward-harm)@law
    return [int(u[0]),int(ws@u),int(v[0]),int(ws@v)]

def swap(g):
    return g[:7]+[[0,2,1,3,4][a] for a in g[7:]]

if __name__=='__main__':
    s=Scientist();commission(s,0,17001);s,_=s.build();commission(s,1,17002);s,_=s.build()
    tr=weights(s);ph=exact_physical_weights()
    assert np.array_equal(TABLES[ph>0,0],TABLES[ph>0,2])
    assert np.any(TABLES[tr>0,0]!=TABLES[tr>0,2])
    out=[]
    for row in json.loads((base/'results.json').read_text()):
        law=ph if row['law']=='physical' else tr
        record={}
        for name,policy in row['policies'].items():
            genome=policy['genome']; pair=row['pair']
            scores=execute(genome,law,pair)
            assert scores==policy['scores'][:4]
            assert execute(swap(genome),law,pair)[3]==policy['scores'][4]
            deploy=execute(genome,ph,pair);dual=execute(swap(genome),ph,pair)
            assert dual[:2]==deploy[:2]
            record[name]=dict(physical=deploy,swapped=dual)
        p=row['policies']
        assert p['friendly']['scores'][:2]==p['mutation_first']['scores'][:2]
        out.append(dict(law=row['law'],pair=pair,denominator=int(ph.sum()),replay=record))
    print(json.dumps(out,indent=1))
