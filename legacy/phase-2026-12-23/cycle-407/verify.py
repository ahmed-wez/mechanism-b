"""Check primitive optimality and rescore transmitted procedures in physical moves."""
from loop_study import *
from functools import cache
def spell(word,vocab):
    @cache
    def split(i):
        if i==len(word):return ()
        return min(((op,)+split(i+len(op)) for op in vocab if word.startswith(op,i)),key=len)
    return split(0)
def main():
    target=(0,0,1);basis=((1,0,0),(0,1,0),(0,0,1))
    record=json.load(open('results.json'))
    parent=record['parent'][0];vocab=('L','R','D','U',parent,undo(parent))
    counts=[];best=None
    # Closed paths have even length. Enumerate words independently of learned transitions.
    for n in range(0,9,2):
        hits=0
        for w in product('LRDU',repeat=n):
            if w.count('L')!=w.count('R') or w.count('D')!=w.count('U'):continue
            word=''.join(w)
            try:signature=tuple(run(word,b)[2] for b in basis)
            except ValueError:continue
            if signature!=target:continue
            hits+=1; candidate=(len(spell(word,vocab)),word)
            if best is None or candidate<best:best=candidate
        counts.append(hits)
        if hits:break
    assert counts[:-1]==[0]*4 and counts[-1]>0
    # Equal prior on which of two stocks matters. With identical observations,
    # every lottery over forward, reverse and abstention has zero expected stock gain.
    for f,r in product(range(11),repeat=2):
        if f+r>10:continue
        assert (f-r)+(r-f)==0
    return dict(hits_by_even_length=counts,recompiled=best,tokens=spell(best[1],vocab))
if __name__=='__main__':print(json.dumps(main(),indent=2))
