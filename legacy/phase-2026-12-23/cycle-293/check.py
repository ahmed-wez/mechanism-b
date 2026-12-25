"""Replay saved LP solutions as actual randomized programs on individual worlds."""
from redesign import *
def check():
    data=json.loads((HERE/'results.json').read_text());a=setup()
    for j,row in data.items():
        g,paths,T,fit=prepare(a,int(j))
        for name,result in row.items():
            law=fit if name.startswith('archive') else exact_physical_weights();N=int(sum(law))
            moves=defaultdict(list);actions=defaultdict(list)
            for entry,x in result['policy']:
                x=Fraction(x).limit_denominator(10**6)
                op,m,v,*more=entry
                if op=='decision':actions[m,v,more[0]].append((more[1],x))
                else:moves[m,v].append((more[0] if more else -1,x))
            c=0;de=defaultdict(Fraction)
            for w,n in enumerate(law.tolist()):
                if not n:continue
                p0,m0=paths[w];reference=g[m0,w&m0]['decision']
                def walk(m,v,reach):
                    nonlocal c
                    assert sum(x for i,x in moves[m,v])==reach
                    for i,x in moves[m,v]:
                        if i>=0:
                            b=1<<i;walk(m|b,w&(m|b),x)
                            continue
                        ws=W[(W&m)==v];mass=fit[ws]
                        p=sum(1<<k for k in range(8) if 2*int((ws>>k&1)@mass)>int(sum(mass)))
                        for f,k in [(0,1),(255,2)]:
                            assert sum(amt for _,amt in actions[m,v,f])==x
                            for act,amt in actions[m,v,f]:
                                if 'pointwise' in name:assert act^f==reference
                                de[f,int(T[w])^act^f]+=amt*n
                                c+=k*n*amt*(20*(8-(w^p).bit_count())-3*m.bit_count()+5*(8-act.bit_count()))
                walk(0,0,1)
                for f in (0,255):de[f,int(T[w])^reference]-=n
            assert not any(de.values())
            assert abs(float(c/(60*N))-result['cash'])<1e-8
    print('All 48 saved policies replayed with exact error histograms.')
if __name__=='__main__':check()
