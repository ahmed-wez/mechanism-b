"""Construct minimum resettable test suites for the live revision port."""
import json,sys
from pathlib import Path
from collections import Counter
import networkx as nx
prior=Path(__file__).resolve().parents[1]/'cycle-191'
sys.path.insert(0,str(prior))
from revisions import build

def solve(machine):
    table,out=machine
    edges=[(s,a,v) for s,row in enumerate(table) for a,v in enumerate(row)]
    graph=nx.DiGraph((s,v) for s,a,v in edges)
    parts=list(nx.strongly_connected_components(graph))
    terminal=[s for s in parts if all(v in s for u in s for v in table[u])]
    assert len(terminal)==1
    sink=terminal[0]
    cut=[(s,a) for s,a,v in edges if s not in sink and v in sink]
    # Each required edge has lower bound 1. Optimize extra traversals and
    # fresh starts under conservation. Split reset via a separate node.
    aux=nx.MultiDiGraph(); balance=Counter()
    for s,a,v in edges:
        balance[s]+=1;balance[v]-=1
        aux.add_edge(s,v,key=a,weight=1)
    # A feasible suite runs one shortest preparation path + one test per edge.
    # Its length bounds the secondary cost of an optimal-reset suite via
    # a simpler bound: shorten untested connecting walks between required edges.
    priority=(len(edges)+len(cut)+2)*(len(table)+1)**2
    for s in range(len(table)):
        aux.add_edge(s,-1,key='stop',weight=0)
    aux.add_edge(-1,0,key='start',weight=priority)
    nx.set_node_attributes(aux,dict(balance),'demand')
    cost,flow=nx.network_simplex(aux)
    routed=nx.MultiDiGraph()
    for s,a,v in edges:
        for _ in range(1+flow[s][v][a]):routed.add_edge(s,v,label=a)
    for s in range(len(table)):
        for _ in range(flow[s][-1]['stop']):routed.add_edge(s,-1,label='stop')
    for _ in range(flow[-1][0]['start']):routed.add_edge(-1,0,label='start')
    lives=[]
    for s,v,k in nx.eulerian_circuit(routed,source=-1,keys=True):
        a=routed[s][v][k]['label']
        if a=='start':lives.append([])
        elif a!='stop':lives[-1].append(a)
    assert len(lives)==len(cut)
    assert sum(map(len,lives))+priority*len(lives)==cost+len(edges)
    return dict(states=len(table),edges=len(edges),component_sizes=list(map(len,parts)),cut=cut,
                lives=lives,steps=sum(map(len,lives)),max_steps=max(map(len,lives)))

def main():
    cases={'base':([[0]*4],[[]])}
    for i in range(1,4):
        cases[str(i)]=json.loads((prior/f'child-{i}.json').read_text())['machine']
    results={}
    for name,m in cases.items():
        scientist=build(m,[0,1,2,3,'pros','retro'],False)
        results[name]=solve(scientist)
        r=results[name];print(name,r['states'],len(r['cut']),r['steps'],r['max_steps'])
    Path('suites.json').write_text(json.dumps(results)+'\n')
if __name__=='__main__':main()
