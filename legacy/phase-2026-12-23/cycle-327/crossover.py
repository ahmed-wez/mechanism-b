from replay import Scientist,build
import numpy as np
import json
from pathlib import Path

def trajectory(pair,first,second,method):
    a,b,events=pair
    learn=[Scientist(z[2][:32]) for z in (a,b)]
    scores=[]
    for k,obs in enumerate(events):
        predictions=[l.predict(row[0]) for l,row in zip(learn,obs)]
        mode=first if k<len(events)//2 else second
        if mode=='H':
            values=[v[0][method] for v in predictions]
        else:
            values=[-v[1][mode] for v in predictions]
        choice=int(values[1]>values[0])
        mag=np.array([y[1] for y in obs])
        excursion=abs(mag-[l.center for l in learn])
        def success(v):
            return float(v[choice]>v[1-choice])+.5*float(v[0]==v[1])
        scores.append([success(excursion),success(-mag)])
        learn[choice].t.append(obs[choice][0])
        learn[choice].y.append(mag[choice])
    return np.array(scores)

pairs,_=build()
split=len(pairs)//2
method=json.loads(Path('procedure.json').read_text())['method']
dev=[np.mean([trajectory(p,j,j,method)[:,1].mean() for p in pairs[:split]]) for j in range(3)]
j=int(np.argmax(dev))
result={}
for a,b in [('H','H'),(j,j),('H',j),(j,'H')]:
    tails=[]
    for pair in pairs[split:]:
        s=trajectory(pair,a,b,method)
        tails.append(s[len(s)//2:].mean(0))
    result[f'{a}/{b}']=np.mean(tails,axis=0).tolist()
print(json.dumps(dict(development_scores=dev,selected=j,second_half=result),indent=2))
