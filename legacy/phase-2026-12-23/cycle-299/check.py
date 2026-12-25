"""Enumerate first-read choices and continuation gains; reprice the outside job on target."""
from attention import *
def independent(law):
    @lru_cache(None)
    def panel(j,m,v):
        yes=[0]*8;mass=0
        for w,p in enumerate(law):
            if w&m!=v:continue
            t=w if j<0 or w>>j&1==0 else 255-w
            mass+=p
            for k in range(8):yes[k]+=p*(t>>k&1)
        return mass,sum(max(n,mass-n) for n in yes)
    @lru_cache(None)
    def gain(j,m,v):
        n,score=panel(j,m,v)
        options=[panel(j,m|b,v)[1]+panel(j,m|b,v|b)[1]-score for b in [1<<k for k in range(8)] if not m&b]
        return max([0]+options)
    def options(j,m,v):
        # Start with zero paid reads. Enumerate all choices for the first read;
        # after each outcome, allocate the remaining read to the higher marginal gain.
        N,A=panel(j,0,0);M,B=panel(-1,m,v)
        base=N*B+M*A
        ab=[base];bb=[B]
        for i in range(8):
            b=1<<i
            score=0
            for obs in (0,b):
                n,a=panel(j,b,obs)
                score+=n*B+M*a+max(M*gain(j,b,obs),n*gain(-1,m,v))
            ab.append(score)
            if m&b:continue
            score=side=0
            for obs in (v,v|b):
                n,h=panel(-1,m|b,obs);delta=gain(-1,m|b,obs)
                side+=h+delta
                score+=n*A+N*h+max(N*delta,n*gain(j,0,0))
            ab.append(score);bb.append(side)
        return F(max(ab),N*M),F(max(bb),M)
    return options,panel
def main():
    blocks=json.loads((HERE/'results.json').read_text())
    src=json.loads((HERE.parent/'cycle-296/results.json').read_text());rs=json.loads((HERE.parent/'cycle-298/results.json').read_text())
    target=exact_physical_weights().tolist();oracle,panel=independent(target);out=[]
    for block,s,r in zip(blocks,src,rs):
        verify,_=independent(s['model']);summary={}
        for x in block['rows']:
            m,v,j=x['mask'],x['val'],x['j']
            o,b=verify(j,m,v)
            assert o==F(x['self_correct']) and b==F(x['side_correct'])
            mass=panel(-1,m,v)[0]
            if not mass:continue
            o,b=oracle(j,m,v);h=[F(r['plans'][2*k]['target'][j]['raw_clients'],sum(target)) for k in range(8)]
            accept=h[j]+b>o;ic=h[j]>max(h[k] for k in range(8) if k!=j)
            key='fresh' if m==0 else 'completed' if m==255 else 'in_progress'
            bucket=summary.setdefault(key,[0,0,0]);bucket[0]+=mass;bucket[1]+=mass*accept;bucket[2]+=mass*(accept and ic)
        out.append(dict(n=block['n'],paid=block['paid'],shares={k:[a/n,c/n] for k,(n,a,c) in summary.items()}))
        print(block['n'],block['paid'],out[-1]['shares'])
    (HERE/'checked.json').write_text(json.dumps(out,indent=2)+'\n')
if __name__=='__main__':main()
