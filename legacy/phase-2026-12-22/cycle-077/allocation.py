"""Optimize a two-recipient release episode, including value of joint information."""
from functools import lru_cache
from fractions import Fraction as F
from itertools import product
from pathlib import Path
import sys,json
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'cycle-076'))
from demand import WORLD

def solve(regime,penalty,wait=8,price=32,local=True,transfer=False,hard=False,prior_i=None):
    # All weights are integers. One wrong route costs 64 ticks. Both wrong adds penalty.
    joint={'linked':(12,0,0,4),'independent':(9,3,3,1),'mixture':(21,3,3,5),'linked_unproven':(12,0,0,4)}[regime]
    if prior_i is not None:
        assert regime=="mixture" and 0<prior_i<1
        a,b=prior_i.numerator,prior_i.denominator
        joint=tuple((b-a)*c+a*i for c,i in zip((12,0,0,4),(9,3,3,1)))
    worlds=[(a,b,joint[2*a[0]+b[0]]*a[3]*b[3]) for a,b in product(WORLD,repeat=2)
            if a[0]<2 and b[0]<2 and (joint[2*a[0]+b[0]] or regime=="linked_unproven")]
    full=(1<<len(worlds))-1
    @lru_cache(None)
    def weight(mask):
        return sum(ws for i,(_,_,ws) in enumerate(worlds) if (mask>>i)&1)
    @lru_cache(None)
    def support_mass(mask):return mask.bit_count()
    def partition(fn):
        groups={}
        for i,w in enumerate(worlds):
            val=fn(w);groups[val]=groups.get(val,0)|(1<<i)
        return tuple(groups.items())
    K=[partition(lambda w,i=i:w[i][1]) for i in range(2)]
    H=[partition(lambda w,i=i:w[i][0]) for i in range(2)]
    bins=[[partition(lambda w,i=i,j=j:w[i][2][j]) for j in range(4)] for i in range(2)]
    # Totals are probability-mass weighted: error count, double-error indicator,
    # extra read count, reference tests, and waits by a recipient.
    def key(m):
        return ((m[5] if hard else 0),64*m[0]+penalty*m[1]+price*(m[2]+m[3])+wait*m[4],m[1],m[0],m[2]+m[3],m[4])
    decisions={}
    @lru_cache(None)
    def dp(mask,reads,active,prior_error):
        mass=weight(mask);best=None
        def offer(v,action):
            nonlocal best
            if best is None or key(v)<key(best):
                best=v
                if transfer:decisions[mask,reads,active,prior_error]=action
        # Commit all remaining tasks, choosing actual lane sizes.
        sites=[i for i in range(2) if active>>i&1]
        for guesses in product((2,4),repeat=len(sites)):
            wrong=[]
            for i,g in zip(sites,guesses):
                wrong.append(mask&dict(K[i]).get(6-g,0))
            mistakes=sum(weight(z) for z in wrong)
            double=weight(wrong[0]&wrong[1]) if len(wrong)==2 else prior_error*mistakes
            unsafe=support_mass(wrong[0]&wrong[1]) if len(wrong)==2 else prior_error*support_mass(wrong[0])
            offer((mistakes,double,0,0,0,unsafe),('commit',guesses))
        def fact(groups,newreads,action,idx=None):
            branches=[mask&g for _,g in groups if mask&g]
            if len(branches)<2:return
            sub=[dp(z,newreads,active,prior_error) for z in branches]
            val=list(map(sum,zip(*sub)))
            if idx is not None:val[idx]+=mass
            offer(tuple(val),action)
        for i in sites:
            used=reads[i]
            if used.bit_count()<3:
                for j in range(1,4):
                    if used>>j&1:continue
                    nxt=list(reads);nxt[i]|=1<<j
                    fact(bins[i][j],tuple(nxt),('read',i,j),2 if used.bit_count()==2 else None)
            if local:fact(H[i],reads,('test',i),3)
        if active==3:
            # Release one task now, then receive its independently counted load before
            # releasing the other. The first task's read slots expire at dispatch.
            for i,g in product(range(2),(2,4)):
                val=[0,0,0,0,mass,0]
                for k,m in K[i]:
                    part=mask&m
                    if not part:continue
                    sub=dp(part,reads,3^(1<<i),int(g!=k))
                    val=[a+b for a,b in zip(val,sub)];val[0]+=(g!=k)*weight(part)
                offer(tuple(val),('wait',i,g))
        return best
    # Both recipients can inspect port zero before any choice; its marginal law
    # is invariant across wirings. Every later query may depend on both readings.
    chunks=[dp(a&b,(1,1),3,0) for _,a in bins[0][0] for _,b in bins[1][0] if a&b]
    counts=list(map(sum,zip(*chunks)));den=weight(full)
    if hard:assert counts[5]==0
    if transfer:
        return replay(regime,decisions,full,bins,K,H,penalty,wait,price,WORLD)
    return dict(objective=F(key(counts)[1],64*den),errors=F(counts[0],den),double=F(counts[1],den),
                extra=F(counts[2],den),tests=F(counts[3],den),waits=F(counts[4],den))
def replay(regime,decisions,full,bins,K,H,penalty,wait,price,WORLD):
    out={};program={}
    for other,joint in [('linked',(12,0,0,4)),('independent',(9,3,3,1))]:
        sums=[0]*5;bad=den=0;records={}
        for x,y in product(WORLD,repeat=2):
            if x[0]>1 or y[0]>1:continue
            w=joint[2*x[0]+y[0]]*x[3]*y[3]
            if not w:continue
            phys=[x,y];den+=w
            history=[];mask=full;reads=[1,1];active=3;err=extra=checks=waits=0
            def observe(table,value):
                history.append(value);return dict(table).get(value,0)
            for i in range(2):mask&=observe(bins[i][0],phys[i][2][0])
            while active and mask:
                act=decisions[mask,tuple(reads),active,err];op=act[0]
                name=','.join(map(str,history))
                assert program.setdefault(name,act)==act
                if op=='read':
                    _,i,j=act;extra+=reads[i].bit_count()==2;reads[i]|=1<<j
                    mask&=observe(bins[i][j],phys[i][2][j])
                elif op=='test':
                    i=act[1];checks+=1;mask&=observe(H[i],phys[i][0])
                elif op=='wait':
                    _,i,g=act;waits+=1;err+=g!=phys[i][1];active^=1<<i
                    mask&=observe(K[i],phys[i][1])
                else:
                    sites=[i for i in range(2) if active>>i&1]
                    for i,g in zip(sites,act[1]):
                        err+=g!=phys[i][1];mask&=observe(K[i],phys[i][1])
                    active=0
            if not mask:
                bad+=w
                # Full support departed: determine each remaining true load with at
                # most one overflow read per site. Charge that full cost conservatively.
                extra+=active.bit_count()
            record=tuple(history)
            records[record]=records.get(record,0)+w
            sums=[v+w*q for v,q in zip(sums,(err,int(err==2),extra,checks,waits))]
        e,t,o,c,wt=[F(s,den) for s in sums]
        out[other]=dict(loss=e+penalty*t/64+price*(o+c)/64+wait*wt/64,
                        errors=e,double=t,contradiction=F(bad,den),
                        records={r:F(m,den) for r,m in records.items()})
    out["program"]=program
    return out

if __name__=='__main__':
    rows=[]
    for penalty in (0,64*64):
        for regime in ('linked','independent','mixture'):
            rows.append(dict(regime=regime,double_loss=penalty//64,**solve(regime,penalty)))
    print(json.dumps(rows,default=str,indent=2))
