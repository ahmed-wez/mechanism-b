"""Exact minimum worst-case reads on unrestricted physical bit completions."""
from gate import ROOT,product,json
from functools import cache

def depths(tree):
    def keys(node):
        if node[0]=='act':return []
        return [(node[1],node[2])]+keys(node[3])+keys(node[4])
    variables=list(dict.fromkeys(keys(tree)))
    worlds=list(product((0,1),repeat=len(variables)))
    labels=[]
    for w in worlds:
        node=tree;path=''
        while node[0]=='read':
            y=w[variables.index(tuple(node[1:3]))];path+=str(y);node=node[3+y]
        labels.append((path,node[1]))
    out=[]
    for dimension in (0,1):
        @cache
        def cost(ids,banned):
            if len({labels[i][dimension] for i in ids})==1:return 0
            choices=[]
            for j,(_,s) in enumerate(variables):
                if banned and s==tree[2]:continue
                branch=[tuple(i for i in ids if worlds[i][j]==y) for y in (0,1)]
                if all(branch):choices.append(1+max(cost(b,False) for b in branch))
            if banned:choices.append(1+cost(ids,False))
            return min(choices)
        ids=tuple(range(len(worlds)))
        out.append([cost(ids,False),cost(ids,True)])
    return out
if __name__=='__main__':
    records=json.loads((ROOT.parent/'cycle-439/controllers.json').read_text())
    for r in records:
        if r['training']=='child' and r['menu']=='triangle' and r['t'] in (2,4):
            print(r['t'],r['trees']['H'],depths(r['trees']['H']))
            def net(k):
                a,b,c,n=r['eval'][k];return 2*a+b-n/64
            print('founder P-H on physical law',net('P')-net('H'))
