"""Clone a successor image before intervening on its command; compare with fresh draws."""
from pathlib import Path
from fractions import Fraction as F
from itertools import product
from authority import population
import json
here=Path(__file__).resolve().parent
science=json.loads((here.parent/'cycle-397/results.json').read_text())['child']
def build(kind,draw):
    child=json.loads(json.dumps(science))
    # Refine a compressed state if changing only one command requires doing so.
    newstates=[];codes=[]
    for i,s in enumerate(child['encode']):
        m=i//4
        flip=(draw==0) if kind=='joint' else (draw==m)
        key=(child['science'][s],tuple(x^int(flip) for x in child['decisions'][s]))
        if key not in newstates:newstates.append(key)
        codes.append(newstates.index(key))
    return json.dumps(dict(encode=codes,states=newstates))
def act(image,m,a,b):
    c=json.loads(image)
    prediction,row=c['states'][c['encode'][4*m+a]]
    return prediction,row[b]
def main():
    images={k:[build(k,t) for t in range(4)] for k in ('joint','split')}
    correct=lambda m,a,b:int(m and b<a)
    records={}
    for k,children in images.items():
        paired=single=distinct=0
        for a,b in product(range(4),repeat=2):
            allanswers=[[act(image,m,a,b) for m in (0,1)] for image in children]
            for m in (0,1):
                assert all(x[m][0]==science['science'][science['encode'][4*m+a]] for x in allanswers)
                single+=sum(x[m][1]==correct(m,a,b) for x in allanswers)
                assert sum(x[m][1]==correct(m,a,b) for x in allanswers)==3
            both=sum(all(x[m][1]==correct(m,a,b) for m in (0,1)) for x in allanswers)
            paired+=both
            if b<a:distinct+=both
        records[k]=dict(single=f'{single}/128',paired=f'{paired}/64',changed_command=f'{distinct}/24',
                        image_bytes=list(map(len,children)))
    # Exposed tradeoff in the original game, with owner and recipient units kept fixed.
    pts=population()+[(F(1),F(0),F(0),F(0),F(0))]
    h=(F(7,2),F(2))
    threshold=max((p[0]-h[0])/(h[1]-p[1]) for p in pts if p[1]<h[1])
    assert all(p[0]+threshold*p[1]<=h[0]+threshold*h[1] for p in pts)
    return dict(records=records,minimum_exchange_weight=str(threshold))
if __name__=='__main__':print(json.dumps(main(),indent=1))
