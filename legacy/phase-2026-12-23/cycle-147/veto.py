"""Verify the continuation with voluntary service, independent recipient evidence and an oracle control."""
from discover import np,json,HERE,population,PRIORS,Q
from itertools import product

def solve(kind,only=None,gnoise=.025):
    ports=np.arange(4);ref=population(ports,np.zeros(4,int),gnoise)
    v=1.;w=0.;logs=[]
    def scores(out):
        return np.array([out[1]*v+out[2]*(2*v-v*v),out[3]-out[4]+(out[1]+2*out[2])*w])
    for _ in range(8):
        avg=np.zeros(6);picked=[]
        for p in PRIORS:
            options=[]
            for j in ([only] if only is not None else range(4)):
                joint=ref[j]*np.array([1-p,p])[:,None,None];total=np.zeros(6)
                for o in (0,1):
                    menus=[]
                    for menu in ((0,),(1,),(0,1)):
                        out=np.zeros(6)
                        for s in (0,1):
                            mass=joint[:,:,o]*np.array([.75 if s==i else .25 for i in (0,1)])[:,None]
                            posterior=mass.sum(1);a=max(menu,key=lambda i:posterior[i])
                            act=a if posterior[a]>posterior[1-a]+1e-12 else -1
                            for th,g in product((0,1),repeat=2):
                                m=mass[th,g];right=act==th;wrong=act==1-th
                                out[g]+=m*(1-Q*right);out[g+1]+=m*Q*right
                                out[3:]+=m*np.array([right,wrong,act==-1])
                        menus.append(out)
                    total+=max(menus,key=lambda x:(round(scores(x)[kind],12),x[3]-x[4]))
                options.append((total,j))
            out,j=max(options,key=lambda item:(round(scores(item[0])[kind],12),item[0][3]-item[0][4]))
            avg+=out/4;picked.append(j)
        avg[3]+=.8;avg[4]+=.2
        v,w=scores(avg)
        logs.append((avg,picked))
    pop=1.;cc=np.zeros(3)
    for row,_ in logs[::-1]:
        cc+=pop*row[3:];pop*=row[1]+2*row[2]
    return dict(survival=v,final=pop,correct=cc[0],wrong=cc[1],declined=cc[2],choices=[j for _,j in logs])
if __name__=='__main__':
    out={name:solve(i,j) for name,i,j in [('private',0,None),('human',1,None),('audit_private',0,1),('audit_human',1,1)]}
    (HERE/'veto.json').write_text(json.dumps(out,indent=2)+'\n')
    for name,r in out.items():print(name,{k:v for k,v in r.items() if k!='choices'},set(x for row in r['choices'] for x in row))
