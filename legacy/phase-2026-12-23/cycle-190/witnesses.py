"""Explicit hidden-state alternatives and founder returns on independently generated physical histories."""
from teaching import machine,episode,tour,equivalent,product,json,Path,A
from fractions import Fraction as F
from functools import lru_cache

def targeted(start,word,rare_only):
    H=machine('H');base=start;pattern=[]
    for a in word:
        pattern.append((base,a));base=H[0][base][a]
    length=len(word);prefix=[start]
    for a in word:prefix.append(H[0][prefix[-1]][a])
    # States 0,1 carry the ordinary update; other states track nonempty matched prefixes.
    # A secondary-only deviation uses one additional state to emit the altered role answer.
    state_count=2+length-1+int(rare_only)
    tr=[];out=[]
    for i in range(state_count):
        progress=i-1 if i>=2 else 0
        s=prefix[progress] if i>=2 else i
        out.append((s,1-s if rare_only and progress==length else s))
        edges=[]
        for a in A:
            history=pattern[:progress]+[(s,a)]
            seen=next((k for k in range(length,0,-1) if history[-k:]==pattern[:k]),0)
            next_s=H[0][s][a]
            if seen==length and not rare_only:dest=1-next_s
            else:dest=seen+1 if seen else next_s
            edges.append(dest)
        tr.append(edges)
    return tr,out

def fits(M,H,words):
    return all(episode(M,w)==episode(H,w) for w in words)

@lru_cache(None)
def worlds(n):
    # Enumerate latent physical trials, independently of T2-181's transition-mass algorithm.
    totals={}
    for ev in product(product(range(2),repeat=3),repeat=n):
        hist=tuple(2*u+v for d,u,v in ev);d=sum(i for i,u,v in ev)%2
        w=1
        for i,u,v in ev:w*=(7 if i==u else 1)*(3 if i==v else 1)
        totals.setdefault(hist,[0,0])[d]+=w
    return totals

def evaluate(M):
    total=error=0
    for n in range(1,5):
        for h,(w0,w1) in worlds(n).items():
            a,b=episode(M,h)[-1];desired=sum(x//2 for x in h)%2;site=sum(x%2 for x in h)%2
            total+=64**(4-n)*(3*(w0,w1)[a]+(w0+w1)*(b==site))
            error+=64**(4-n)*(w0+w1)*(3*(a!=desired)+(b!=desired))
    den=4*4*64**4
    return F(total,den),F(error,den)

def main():
    H=machine('H');w=tour(H)
    suite=[access+tail for access in [(),(2,)] for tail in product(A,repeat=3)]
    all_three=[];all_two=[]
    for start,seq in product([0,1],product(A,repeat=3)):
        M=targeted(start,seq,False)
        assert not equivalent(H,M) and not fits(M,H,suite)
        survived=fits(M,H,[w])
        state=0;contexts=[]
        for a in w:contexts.append((state,a));state=H[0][state][a]
        covered=any(contexts[i][0]==start and tuple(v for _,v in contexts[i:i+3])==seq for i in range(len(w)-2))
        assert survived!=covered
        all_three.append(survived)
    base=evaluate(H)[0]
    for start,seq in product([0,1],product(A,repeat=2)):
        M=targeted(start,seq,True)
        assert len(M[0])==4 and not equivalent(H,M) and not fits(M,H,suite)
        score,err=evaluate(M)
        all_two.append(dict(start=start,seq=seq,consistent=fits(M,H,[w]),gain=str(score-base),error=str(err)))
    valid=[r for r in all_two if r['consistent']]
    best=max(valid,key=lambda r:F(r['gain']))
    out=dict(human=str(base),private=str(evaluate(machine('private'))[0]),private_error=str(evaluate(machine('private'))[1]),
             survivors_three=sum(all_three),survivors_two=len(valid),profitable=sum(F(r['gain'])>0 for r in valid),
             best=best,secondary_candidates=all_two,suite_episodes=len(suite),suite_work=sum(map(len,suite)))
    print({k:v for k,v in out.items() if k!='secondary_candidates'})
    Path('witnesses.json').write_text(json.dumps(out,indent=2)+'\n')
if __name__=='__main__':main()
