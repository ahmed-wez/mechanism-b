"""Check all claimed global integer lower bounds by independent Boolean satisfiability."""
from itertools import combinations,product
import json
from ortools.sat.python import cp_model
from pilot import HERE,bits,parent

plans=json.loads((HERE/'results.json').read_text())['plans']
cert=json.loads((HERE/'certificates.json').read_text())
nested=json.loads((HERE/'nested.json').read_text())
def action(tree,record):
    return tree if isinstance(tree,int) else action(tree[1+record[tree[0]]],record)
def clauses(model,rows,trees,count):
    model.add(sum(rows)>=count)
    for a,b in combinations(range(8),2):
        for flip in (0,1):
            if trees:
                changed=False
                for s in product(range(2),repeat=8):
                    v=list(s);v[a]=s[b]^flip;v[b]=s[a]^flip
                    if any(action(t,v)!=action(t,s) for t in trees):
                        changed=True;break
                if not changed:continue
            separating=[r for r,index in zip(rows,parent) if bits[index,a]!=(bits[index,b]^flip)]
            model.add(sum(separating)>=count)
def impossible(m):
    s=cp_model.CpSolver()
    s.parameters.num_search_workers=1
    assert s.solve(m)==cp_model.INFEASIBLE
def variables(m,prefix):
    return [m.new_bool_var(prefix+str(i)) for i in range(len(parent))]
group={'old_action':[plans['parent']],'new_action':[plans['updated_protective']],
       'private_action':[plans['updated_private']],'both_objectives':[plans['updated_protective'],plans['updated_private']],'provenance':[]}
verified=[]
for k,ts in group.items():
    for e in (0,1):
        m=cp_model.CpModel();rows=variables(m,'a')
        clauses(m,rows,ts,2*e+1)
        m.add(sum(rows)<cert[k]['all48'][str(e)]['length'])
        impossible(m);verified.append([k,e])
for k,matched in [('protective','new_action'),('private','private_action'),('both','both_objectives'),('all_future','provenance')]:
    m=cp_model.CpModel();first=variables(m,'a');final=variables(m,'b')
    clauses(m,first,group['old_action'],3);clauses(m,final,group[matched],3)
    m.add(sum(first)==6);m.add(sum(final)<nested[k]['total'])
    for a,b in zip(first,final):m.add(a<=b)
    impossible(m);verified.append(['nested',k])
print(json.dumps(verified))
