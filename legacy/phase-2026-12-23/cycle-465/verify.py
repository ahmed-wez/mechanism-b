"""Check same-specimen losses by intersecting observable leaves in each panel law."""
from coupling import ROOT,records,MENUS,TABLES,laws,np,json
from preserve import leaves
def check(r):
    m,t=r['menu'],r['t']
    old=records['parent',m,t]['trees']['H']
    new=records['child',m,t]['trees'][r['kind']]
    total=0
    for left,a in leaves(old,MENUS[m]):
        for right,b in leaves(new,MENUS[m]):
            conditions=left+right+((a,t,1),(b,t,0))
            weight=1.
            for i in range(3):
                mask=np.ones(256,dtype=bool)
                for panel,site,value in conditions:
                    if panel==i:mask &= TABLES[:,site]==value
                weight*=laws[2][mask].sum()
            total+=weight
    assert abs(total-r['physical'])<1e-11
rows=json.loads((ROOT/'results.json').read_text())
for row in rows:check(row)
print('Leaf-intersection verification passed for',len(rows),'comparisons.')
