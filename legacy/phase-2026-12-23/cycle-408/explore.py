"""Find and physically replay an optimal conditional safety record."""
from itertools import product,combinations
from ortools.sat.python import cp_model
from pathlib import Path
import json
W=list(product(range(3),repeat=3))
def design(m):
    p=cp_model.CpModel()
    c=[[p.new_bool_var(f'w{i}_{k}') for k in range(m)] for i in range(len(W))]
    for row in c:p.add_exactly_one(row)
    p.add(c[0][0]==1)
    # Every partial observation face must have an absent label on a remaining coordinate.
    for face in product(range(-1,3),repeat=3):
        todo=[j for j,v in enumerate(face) if v<0]
        if not todo:continue
        ids=[i for i,w in enumerate(W) if all(a<0 or a==b for a,b in zip(face,w))]
        for k in range(m):
            opts=[]
            for j,v in product(todo,range(3)):
                b=p.new_bool_var('')
                for i in ids:
                    if W[i][j]==v:p.add_implication(b,c[i][k].Not())
                opts.append(b)
            p.add_bool_or(opts)
    solver=cp_model.CpSolver()
    solver.parameters.num_search_workers=1
    solver.parameters.max_time_in_seconds=45
    res=solver.solve(p)
    if res not in (cp_model.OPTIMAL,cp_model.FEASIBLE):
        return solver.status_name(res),None
    return 'feasible',[next(k for k in range(m) if solver.value(row[k])) for row in c]
def plan(ids,todo):
    if len(ids)==1:return {'answer':W[ids[0]]}
    for j,v in product(todo,range(3)):
        if all(W[i][j]!=v for i in ids):
            nextj=tuple(t for t in todo if t!=j)
            children={str(a):plan(sub,nextj) for a in range(3)
                      if (sub:=[i for i in ids if W[i][j]==a])}
            return {'axis':j,'setting':v,'after':children}
    raise ValueError('unresolvable')
def replay(program,w):
    reads=0
    while 'answer' not in program:
        j,v=program['axis'],program['setting'];actual=w[j]
        assert v!=actual
        # Instrument emits signed deflection, from which actual = setting + deflection.
        obs=actual-v
        program=program['after'][str(v+obs)];reads+=1
    assert tuple(program['answer'])==w
    return reads
def main():
    status,labels=design(4)
    if status=='INFEASIBLE':
        status2,labels=design(5)
        assert status2=='feasible'
    assert labels is not None,status
    m=1+max(labels)
    trees=[plan([i for i,k in enumerate(labels) if k==j],(0,1,2)) for j in range(m)]
    child=json.loads(json.dumps(trees))
    counts=[replay(child[k],w) for w,k in zip(W,labels)]
    # Nonadaptive fixed settings correspond to 2x2x2 boxes.
    allmask=(1<<27)-1
    boxes=[sum(1<<i for i,w in enumerate(W) if all(x!=y for x,y in zip(w,setting))) for setting in W]
    def cover(ss):
        mask=0
        for s in ss:mask|=s
        return mask==allmask
    static=next(k for k in range(4,9) if any(cover(s) for s in combinations(boxes,k)))
    return dict(four_status=status,labels=labels,trees=trees,reads=counts,static=static)
if __name__=='__main__':print(json.dumps(main(),indent=1))
