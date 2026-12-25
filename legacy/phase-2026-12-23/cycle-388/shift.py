from prototype import *
expanded=tuple(material(x,y) for x,y in product(range(-3,4),repeat=2))
novel=[w for w in expanded if w not in types]
def close(w,rect):
    ids=expanded;reads=[]
    while True:
        for op in ops:
            obs={observe(j,op,rect) for j in ids}
            if len(obs)>1 and 'lost' not in obs:
                actual=observe(w,op,rect);reads.append((op,actual))
                ids=tuple(j for j in ids if observe(j,op,rect)==actual);break
        else:return ids
out={}
for mode in (False,True):
    solve,forecast=learner('safe',mode)
    replayed=replay(solve,forecast,'safe',mode,4,types,novel)
    groups={close(w,mode) for w in expanded}
    hits=sum(sum(max(sum(label(w,t)==a for w in g) for a in (-1,0,1)) for t in targets) for g in groups)
    amb=[g for g in groups if any(len({label(w,t) for w in g})>1 for t in targets)]
    out[str(mode)]=dict(unseen=len(novel),lost=sum(r['lost'] for r in replayed),empty=sum(r['unexpected'] for r in replayed),
           robust_unlimited_accuracy=str(F(hits,len(expanded)*len(targets))),groups=len(groups),
           unresolved_states=sum(map(len,amb)),examples=sorted(amb)[:2])
print(json.dumps(out,indent=1))
