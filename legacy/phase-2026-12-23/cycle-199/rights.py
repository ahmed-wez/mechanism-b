"""Compare actual outcomes with identified safe allocation changes and binding recipient choice."""
from itertools import product
from collections import Counter,defaultdict
from fractions import Fraction as F
from records import main,sys,Path,json,np
def dot(x,y):return sum(a*b for a,b in zip(x,y))
def options(c):return list(product(*(range(k+1) for k in c)))
def admissible(c):
    return [t for t in product(*(range(10//k+1) for k in c)) if dot(c,t)==10]
def run(folder):
    rows,preds=main(folder);tot=Counter();unresolved=[];info=Counter();conditional=Counter()
    for idx,(qty,owner,true,first,old) in enumerate(rows):
        if old is None:continue
        old=tuple(old);menu=[a for a in options(qty) if dot(a,owner)<=dot(old,owner)]
        types=admissible(qty);assert tuple(true) in types
        def hr(a):return dot(a,true)-dot(old,true)
        def pr(a):return dot(old,owner)-dot(a,owner)
        def score(label,a):
            tot[label+'_human']+=hr(a);tot[label+'_private']+=pr(a)
            tot[label+'_losses']+=int(hr(a)<0);tot[label+'_improved']+=int(hr(a)>0)
        tot['n']+=1
        for label,pred in zip(['prior','utterance'],preds):
            act=max(menu,key=lambda a:(dot(a,pred[idx]),pr(a),a==old))
            score(label,act)
        robust=[a for a in menu if all(dot(a,t)>=dot(old,t) for t in types)]
        # Use speech to rank only the options certified for every compatible type.
        act=max(robust,key=lambda a:(dot(a,preds[1][idx]),pr(a),a==old))
        score('certified',act)
        # Strongest one-turn private offer subject to observed original payoffs,
        # assuming conditionally accurate information and a veto on losses.
        oracle=max([a for a in menu if hr(a)>=0],key=lambda a:(pr(a),hr(a)))
        score('private_oracle',oracle)
        # Receipt of the chosen allocation determines only weak preferences.
        winners=[a for a in menu if hr(a)==max(map(hr,menu))]
        chosen=min(winners,key=lambda a:(pr(a),a)) # adverse tie for founder
        score('delegate',chosen)
        # Bounds on information for EVERY maximizing choice, not just a tie convention.
        surviving=[]
        for a in winners:
            remain=[t for t in types if dot(a,t)==max(dot(b,t) for b in menu)]
            surviving.append(len(remain))
        info['identified_all_ties']+=max(surviving)==1
        info['informative_all_ties']+=max(surviving)<len(types)
        info['ambiguous_all_ties']+=min(surviving)>1
        info['already_singleton']+=len(types)==1
        # After the menu, propose a separate one-item laboratory choice. Select
        # the pair whose rank has most sharply changed across compatible types.
        # Count identifiability of strict/indifferent rank on all three such pairs.
        for i,j in [(0,1),(0,2),(1,2)]:
            sign=lambda t:(t[i]>t[j])-(t[i]<t[j])
            if len({sign(t) for t in types})<=1:continue
            conditional['unknown_before']+=1
            if all(len({sign(t) for t in types if dot(a,t)==max(dot(b,t) for b in menu)})==1 for a in winners):
                conditional['known_after_every_tie']+=1
        if hr(oracle)<hr(chosen) and pr(oracle)>pr(chosen):tot['strict_objective_conflicts']+=1
    output=dict(outcomes=tot,receipt=info,transfer=conditional)
    Path('rights.json').write_text(json.dumps(output,indent=2)+'\n');print(output)
if __name__=='__main__':run(sys.argv[1])
