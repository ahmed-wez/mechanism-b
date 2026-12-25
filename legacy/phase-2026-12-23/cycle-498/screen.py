import json
from gate import plans,problem,root
rows=[]
for site in range(8):
    for k in (1.5,2,4):
        p,h,_=plans(site,k)
        v=problem(p,h)
        full=problem(p,h,1)['gain']
        row=dict(site=site,k=k,safe_ceiling=v and v['accuracy'],full_gain=full)
        rows.append(row)
        print(row)
(root/'screen.json').write_text(json.dumps(rows,indent=2)+'\n')
