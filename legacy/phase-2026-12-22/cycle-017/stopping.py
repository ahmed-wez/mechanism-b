"""Minimize combined crew, reserve and service labor on the performed reference task."""
from functools import lru_cache
from itertools import product
import json
from lineage import lab,HERE
def optimize(batch,direct=False):
    tasks=list(product((0,1),range(-12,13)))
    @lru_cache(None)
    def best(states):
        # Scores sum over equiprobable states so comparisons use integers.
        choices=[(4*batch*sum(lab.WORLD[i][0]!=sign for i in states),dict(sign=sign)) for sign in (-4,4)]
        if direct:choices.append((6*len(states),dict(direct=True)))
        for task in tasks:
            groups=[[],[]];work=0
            for i in states:
                route,effort,loads=lab.choose(*lab.WORLD[i],task)
                work+=effort[route]+(1-task[0])*loads[route]
                groups[route].append(i)
            if not all(groups):continue
            left,right=[best(tuple(group)) for group in groups]
            choices.append((work+left[0]+right[0],dict(task=task,children=[left[1],right[1]])))
        return min(choices,key=lambda pair:pair[0])
    score,plan=best(tuple(range(len(lab.WORLD))))
    def follow(world,linked):
        node=plan;cost=trials=0
        while 'task' in node:
            task=node['task']
            r,effort,loads=lab.choose(*world,task,linked)
            cost+=effort[r]+(1-task[0])*loads[r];trials+=1
            node=node['children'][r]
        if 'direct' in node:return 6+cost,False,trials+1
        return cost,node['sign']!=world[0],trials
    rows=[follow(w,False) for w in lab.WORLD]
    assert sum(cost+4*batch*err for cost,err,_ in rows)==score
    return dict(batch=batch,total_times_six=score,plan=plan,rows=rows,
                linked=[follow(w,True) for w in lab.WORLD])
if __name__=='__main__':
    rows={f'{d}_{ref}':optimize(d,ref) for d in (1,2,3,4,8) for ref in (False,True)}
    (HERE/'stopping.json').write_text(json.dumps(rows,indent=2))
    for k,v in rows.items():print(k,v['total_times_six']/6,sum(r[1] for r in v['rows']),v['plan'].get('task',list(v['plan'])))
