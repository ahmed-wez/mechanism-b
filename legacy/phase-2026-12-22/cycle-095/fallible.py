"""Select distinct retrospective file reviews and replay all single transcription errors."""
import json
from itertools import product, combinations
from transfer import make

def run():
    bank=make('heathrow',range(2021,2024),'tmax')
    extra=make('heathrow',(2021,),'rain')
    # Each informative case isolates one of the two endpoints of the three candidate periods.
    def candidates(bank,left,right):
        return [j for j,v in bank.items() if v[left]!=v[right]]
    old_counts=[len(candidates(bank,*pair)) for pair in ((0,1),(1,2))]
    best=next(k for k,v in extra.items() if v[0]!=v[1])
    bank[best]=extra[best]
    probes=[(j,p) for p in (0,1) for pair in ((0,1),(1,2)) for j in candidates(bank,*pair)[:3]]
    assert len(set(probes))==12
    hypotheses=list(product(range(3),repeat=2))
    words={h:tuple(bank[j][h[p]] for j,p in probes) for h in hypotheses}
    def dist(a,b): return sum(i!=j for i,j in zip(a,b))
    minimum=min(dist(words[a],words[b]) for a,b in combinations(words,2))
    assert minimum==3
    tested=0
    for true,word in words.items():
        for corrupt in range(-1,len(word)):
            seen=tuple(bit^int(i==corrupt) for i,bit in enumerate(word))
            assert [h for h,w in words.items() if dist(w,seen)<=1]==[true]
            tested+=1
    return dict(original_available=old_counts,extra=best,probes=probes,min_distance=minimum,
                transcripts_verified=tested)
if __name__=='__main__':print(json.dumps(run(),indent=2))
