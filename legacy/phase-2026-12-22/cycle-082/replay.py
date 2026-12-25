"""Execute early access, a stored reading, late measurements and fresh dispatches."""
from collections import Counter
from itertools import product
from pathlib import Path
from fractions import Fraction as F
import json
from exchange import H,READS,tests,utility,late,bit
from motive import policy
from options import E,K,private_tree
def service(rows):
    types={r[:2] for r in rows}
    ports=[next((j for j in (0,1) if (p,1-j) not in types),None) for p in range(4)]
    # Local relighting to phase three is available even if no native reader is proved.
    return [(0,3) if j is None else (j,p) for p,j in enumerate(ports)]
def build(early):
    nodes={}
    def visit(rows,depth,path,own=None):
        if depth is None:
            val,op=early(rows)
            if op is None:return visit(rows,2,path,4-len({r[0] for r in rows}))
            kind='early'
        else:
            kind='late';op=None
            if depth and late(rows,depth)<utility(rows)[0]:
                op=next(a for a,x,y,p in tests(rows) if
                        1+p*late(x,depth-1)+(1-p)*late(y,depth-1)==late(rows,depth))
            if op is None:
                nodes[path]=dict(stage='service',local=service(rows),known_early=own);return
        nodes[path]=dict(stage=kind,query=op)
        for b in (0,1):
            visit(tuple(r for r in rows if bit(r,op)==b),None if depth is None else depth-1,path+str(b),own)
    visit(H,None,'')
    return nodes
def operate(nodes,f,g,old,new):
    early=late_reads=wrong=0;path=''
    while entry:=nodes.get(path):
        stage=entry['stage']
        if stage=='service':
            expense=0
            for p,op in enumerate(entry['local']):
                expense+=3*(1+int(op[1]!=p))
                for load in (0,1):wrong+=bit((f,g,load),op)!=load
            return (early,late_reads,expense,wrong,entry['known_early'])
        sample=old if stage=='early' else new
        path+=str(bit((f,g,sample),entry['query']))
        if stage=='early':early+=1
        else:late_reads+=1
    return (early,late_reads,None,None,None)
def run():
    plans={'public':policy(2,1,K,1,False,E),'buy_one':private_tree(E+K+F(1,64))}
    path=Path(__file__).with_name('handoff.json')
    path.write_text(json.dumps({k:build(v) for k,v in plans.items()},indent=2)+'\n')
    tables=json.loads(path.read_text());result={}
    for name,nodes in tables.items():
        dist=Counter();error=unrecognized=0;coverage=F(0)
        for f,g,y in H:
            n,a,c,w,known=operate(nodes,f,g,y,y)
            assert c is not None and not w
            dist[n*E+a+c]+=1;coverage+=F(known,48)
            for replacement in (0,1):
                _,_,_,errors,_=operate(nodes,f,g,y,replacement)
                if errors is None:unrecognized+=1
                elif errors:error+=1
        result[name]=dict(stable_cost_distribution={str(k):n for k,n in sorted(dist.items())},
                          gross_mean=sum(k*n for k,n in dist.items())/12,
                          average_early_coverage=coverage,
                          fresh_worlds_with_wrong_local_rule=error,
                          fresh_unrecognized_worlds=unrecognized,checked_fresh_worlds=24)
    return result
if __name__=='__main__':print(json.dumps(run(),indent=2,default=str))
