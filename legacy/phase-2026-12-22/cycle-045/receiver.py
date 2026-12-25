"""Compile field and reference strokes from a small labeled standards bench."""
from itertools import product, permutations
from pathlib import Path
import json


def stroke(mode, action, target, reversal=False):
    inputs={'empty':0,'filled':1,'field':target ^ reversal}
    return mode[inputs[action]]


def learn():
    trials = []
    for mode in product(range(2),repeat=2):
        for target in (0,1):
            trials.append((target,{s:stroke(mode,s,target) for s in actions}))
    candidates=[]
    for length in (1,2,3):
        for seq in permutations(actions,length):
            possible={}
            for label,obs in trials:
                word=''.join(str(obs[s]) for s in seq)
                possible.setdefault(word,set()).add(label)
            table={w:next(iter(labels)) for w,labels in possible.items() if len(labels)==1}
            valid=sum(''.join(str(obs[s]) for s in seq) in table for _,obs in trials)
            candidates.append((-valid,length,seq,table))
    score,length,seq,table=min(candidates)
    return {'sequence':seq,'table':table,'training_strokes':len(trials)*3,
            'possible_words':sorted({''.join(str(obs[s]) for s in seq) for _,obs in trials}),
            'sequences_considered':len(candidates)}


def apply(record, mode, target, reversal):
    word=''
    for n,s in enumerate(record['sequence'],1):
        word+=str(stroke(mode,s,target,reversal))
        labels={record['table'].get(w) for w in record['possible_words'] if w.startswith(word)}
        if len(labels)==1 and None not in labels:
            return next(iter(labels)),n
    return None,len(word)


if __name__=='__main__':
    actions=('empty','field','filled')
    file=Path(__file__).with_name('receiver-method.json')
    file.write_text(json.dumps(learn(),indent=2)+'\n')
    method=json.loads(file.read_text())
    for reversal in (False,True):
        totals=dict(tests=0,certified=0,wrong=0,strokes=0)
        for mode in product(range(2),repeat=2):
            for target in (0,1):
                pred,n=apply(method,mode,target,reversal)
                totals['tests']+=1
                totals['strokes']+=n
                totals['certified']+=pred is not None
                totals['wrong']+=pred is not None and pred!=target
        print(reversal, totals)

    # The local tray advances on actual deposits, even with a partially diverted
    # shipment. The external evaluator scores independently from the shipment split.
    from qualify import cases
    counts=dict(configurations=0,replies=0,wrong=0,strokes=0)
    for _,sent in cases(14,(2,3)):
        for diverted in range(sent+1):
            tray=[False]*5
            for item in range(diverted,sent):
                tray[min(item-diverted,4)]=True
            for mode in product(range(2),repeat=2):
                prediction,n=apply(method,mode,int(all(tray)),False)
                counts['configurations']+=1
                counts['replies']+=prediction is not None
                counts['wrong']+=prediction is not None and prediction!=int(sent-diverted>=5)
                counts['strokes']+=n
    assert counts['wrong']==0
    print('partial diversions',counts)
