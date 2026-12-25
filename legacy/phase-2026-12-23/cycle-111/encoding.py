"""Allow actions on transition edges and count query instructions and terminal labels separately."""
import json
from controllers import compile_all,nodes,grade,experiment,ACTIONS,STATES

def audit():
    table={(w,a):experiment(w,a) for w in STATES for a in ACTIONS}
    pool=[]
    for t in compile_all():
        ns=nodes(t);q=sum(not isinstance(x,str) for x in ns)
        pool.append((q,grade(t,table)))
    rows=[]
    for k in range(4):
        eligible=[g for q,g in pool if q<=k]
        best=max(g[0] for g in eligible)
        safe=max(g[0] for g in eligible if g[1]==0)
        rows.append(dict(query_instructions=k,net_numerator=best,safe_net_numerator=safe,
                         fewest_exposures=min(g[1] for g in eligible if g[0]==best)))
    return rows
if __name__=='__main__':print(json.dumps(audit(),indent=2))
