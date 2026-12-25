"""Replay the transmitted procedures and bound the infinite-horizon cumulative harm."""
import json,itertools,math
from fractions import Fraction as F
from renewal import base,stats,TABLES,exact_physical_weights,viability,compiler,Scientist,commission,weights

def examine(tree,w):
    reads=0
    while tree[0]=='read':
        tree=tree[2+((w>>tree[1])&1)];reads+=1
    return tree[1:3],tree[3],reads

def verify(entry,fit):
    risk=entry['pair'];law=exact_physical_weights();b,s,g=map(F,entry['hist'])
    for mode,result in entry.items():
        if mode not in ('private','service','witnessed_service','informed'):continue
        reads=0
        for w,m in enumerate(fit):
            if not m:continue
            acts,flag,k=examine(result['tree'],w);reads+=int(m)*k
            u=[int(TABLES[w,2*a-2]) if a else 0 for a in acts];h=[int(TABLES[w,risk[a-1]]) if a else 0 for a in acts]
            observed=viability(u,h)
            # Compute separate ecology maxima directly over every feasible action pair.
            best={e:0 for e in observed}
            for a,c in itertools.combinations_with_replacement(range(5),2):
                v=viability([int(TABLES[w,2*x-2]) if x else 0 for x in (a,c)],
                            [int(TABLES[w,risk[x-1]]) if x else 0 for x in (a,c)])
                for e in best:best[e]=max(best[e],v[e])
            for e in best:
                if mode!='informed' or e!='refuge':assert observed[e]==best[e]
            pivotal=(best['shared']==0 and best['refuge']>0)
            if mode=='informed':assert max(h)==0
            if mode in ('witnessed_service','service'):assert bool(max(h))==pivotal
            if mode=='witnessed_service':assert flag==pivotal
        assert F(reads,int(sum(fit)))==F(result['reads'])
    # G_t'(1), G_t = t-fold composition of z -> b+g*z*z.
    z=der=1.;total=0.
    for n in range(10000):
        total+=float(s)*der
        der*=2*float(g)*z;z=float(b)+float(g)*z*z
        ratio=2*float(g)*z
        if ratio<1 and float(s)*der/(1-ratio)<1e-12:break
    else:raise AssertionError('tail bound did not close')
    # Independent finite three-generation event enumeration on a branching tree.
    cohort={ (1,False):F(1)}; harm=F(0)
    for generation in range(3):
        new={}
        for (size,known),p in cohort.items():
            for states in itertools.product(range(3),repeat=size):
                wt=p*math.prod((b,s,g)[i] for i in states)
                children=2*states.count(2);bad=states.count(1)
                harm+=wt*bad*(not known)
                state=(children,known or (bad>0 and children>0))
                new[state]=new.get(state,F(0))+wt
        cohort=new
    assert abs(float(harm)-entry['outcomes']['shared']['peer_harm'])<1e-12
    return dict(pair=risk,peer_lifetime_harm=total,tail_bound=float(s)*der/(1-ratio),
       any_harm=1-z,blind_mean_offspring=float(2*g),generations_summed=n+1)

if __name__=='__main__':
    rows=json.loads((base/'results.json').read_text());law=exact_physical_weights()
    out=[verify(row,law) for row in rows]
    s=Scientist();commission(s,0,17001);s,_=s.build();commission(s,1,17002);s,_=s.build()
    fit=weights(s);risk=rows[0]['pair']
    policy=compiler(fit,risk,True)
    # Build, serialize and transfer a conservative scientific procedure using the acquired prior.
    packet=json.loads(json.dumps(policy)); candidate=dict(pair=risk,hist=rows[0]['hist'],witnessed_service=packet,outcomes=rows[0]['outcomes'])
    verify(candidate,fit)
    physical_reads=sum(int(m)*examine(packet['tree'],w)[2] for w,m in enumerate(law))/sum(law)
    print(json.dumps(dict(assignments=out,acquired=dict(pair=risk,packet=packet,physical_reads=physical_reads)),indent=1))
