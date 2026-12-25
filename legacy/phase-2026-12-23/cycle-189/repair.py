"""Physical word allocation and matched repair for the recurrent organisms."""
from crossover import np,score,F,Path,json
CHECKS=(1,2,4,8)
SLOTS=[j for j in range(1,16) if j not in CHECKS]
def encode(g,exposed):
    loc=[i for i in range(12) if i!=exposed]
    word=(g>>exposed&1)<<15
    syndrome=0
    for i,j in zip(loc,SLOTS):
        if (g>>i)&1:word|=1<<(j-1);syndrome^=j
    for j in CHECKS:
        if syndrome&j:word|=1<<(j-1)
    return word

def decode(word,exposed):
    syndrome=0
    for j in range(1,16):
        if word>>(j-1)&1:syndrome^=j
    if syndrome:word^=1<<(syndrome-1)
    g=(word>>15&1)<<exposed
    for i,j in zip([z for z in range(12) if z!=exposed],SLOTS):
        g|=(word>>(j-1)&1)<<i
    return g

def main():
    idx=np.arange(4096)
    pay=sum((3*score(n,8)[0].ravel()+score(n,0)[0].ravel())*64**(4-n) for n in range(1,5))
    denom=4*4*8*64**4
    rows={}
    for name in ['unused','partial']:
        if name=='unused':v=4*pay+sum(pay[idx^(1<<b)] for b in range(12));ex=np.zeros(4096,int)
        else:
            options=np.array([15*pay+pay[idx^(1<<b)] for b in range(12)])
            v=options.max(axis=0);ex=options.argmax(axis=0)
        best=int(np.argmax(v));k=972
        rows[name]=dict(best=best,exposed=int(ex[best]),faithful_exposed=int(ex[k]),
            advantage=str(F(int(v[k]-v[best]),16*denom)),clean_ceiling=str(F(int(pay.max()),denom)),
            winner_score=str(F(int(v[best]),16*denom)))
    # Exhaustive physical-word check on the two chosen founders, all 16 mutations.
    for g in [972,rows['partial']['best']]:
        b=rows['partial']['exposed' if g!=972 else 'faithful_exposed']
        word=encode(g,b)
        assert all(decode(word^(1<<i),b)==(g^(1<<b) if i==15 else g) for i in range(16))
    # Stronger baseline with fixed, common exposed locus picked by the private competitor.
    # Every possible 16-bit message is feasible, including deliberately noncanonical words.
    b=rows['partial']['exposed']
    raw=np.arange(65536)
    decoded=np.array([decode(int(w),b) for w in raw])
    score_words=sum(pay[decoded[raw^(1<<i)]] for i in range(16))
    v1=int(score_words[decoded==972].max());v2=int(score_words[decoded!=972].max())
    rows['all_words']=dict(exposed=b,advantage=str(F(v1-v2,16*denom)),winners=int((score_words==score_words.max()).sum()))
    Path('repair.json').write_text(json.dumps(rows,indent=2)+'\n');print(rows)
if __name__=='__main__':main()
