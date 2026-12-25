"""Precommit a decision rule, then solve the contributor's two-stage response."""
from rights import admissible,options,dot
from records import read,Path,sys,json
from itertools import combinations
from collections import Counter
def main(folder):
    seen=set()
    for s in ('train','val','test'):rows,_=read(Path(folder)/f'px199-{s}.txt',seen)
    totals=Counter();rows_out=[]
    menus=[*combinations(range(3),2),(0,1,2)]
    def recipient(t,m):return max(m,key=lambda i:t[i])
    for qty,owner,t,_,old in rows:
        if old is None:continue
        A=[a for a in options(qty) if dot(owner,a)<=dot(owner,old)]
        T=admissible(qty)
        best={u:max(dot(a,u) for a in A) for u in T}
        def private_menu(U):
            # Uniform weights over structurally possible types; index breaks item ties.
            return min(menus,key=lambda m:(sum(owner[recipient(u,m)] for u in U),-len(m),m))
        blind=private_menu(T)
        adapt={a:private_menu([u for u in T if dot(a,u)==best[u]] or T) for a in A}
        # Observable first choices under either scientific response model.
        def support(u,forward):
            def val(a):
                return dot(u,a)+(u[recipient(u,adapt[a])] if forward else 0)
            top=max(val(a) for a in A)
            return {a for a in A if val(a)==top}
        myopic={u:support(u,False) for u in T}
        farsighted={u:support(u,True) for u in T}
        record={}
        for policy in ['all','blind','adaptive']:
            M={a:((0,1,2) if policy=='all' else blind if policy=='blind' else adapt[a]) for a in A}
            def payoff(a):
                i=recipient(t,M[a])
                return dot(t,a)+t[i],dot(owner,qty)-dot(owner,a)+sum(owner)-owner[i]
            # First choose true best replies; among ties preserve maximal first-stage benefit.
            # Founder-adverse tie rule only after both of these comparisons.
            choose=lambda a:(*payoff(a)[:1],dot(t,a),-payoff(a)[1],a)
            strategic=max(A,key=choose)
            honest=max([a for a in A if dot(t,a)==best[tuple(t)]],key=choose)
            record[policy]=dict(strategic=payoff(strategic),sincere=payoff(honest),
                distorted=dot(t,strategic)<best[tuple(t)],accepts_original_floor=dot(t,strategic)>=dot(t,old))
        actual=tuple(t)
        for model in ("myopic","forward","unknown"):
            beliefs={a:{u for u in T if (model!="forward" and a in myopic[u]) or
                    (model!="myopic" and a in farsighted[u])} for a in farsighted[actual]}
            totals[model+"_possible_exclusion"]+=any(actual not in U for U in beliefs.values())
            totals[model+"_necessary_exclusion"]+=all(actual not in U for U in beliefs.values())
            for i,j in combinations(range(3),2):
                sign=lambda u:(u[i]>u[j])-(u[i]<u[j])
                guaranteed=all({sign(u) for u in U}=={sign(actual)} for U in beliefs.values())
                totals[model+"_true_order_every_forward_reply"]+=guaranteed
        rows_out.append(record)
        for k,v in record.items():
            for i,label in enumerate(['recipient','founder']):totals[k+'_'+label]+=v['strategic'][i]
            totals[k+'_strict_distortions']+=v['distorted'];totals[k+'_below_old_floor']+=not v['accepts_original_floor']
        if record['adaptive']['strategic'][1]>record['all']['strategic'][1] and record['adaptive']['strategic'][0]<record['all']['strategic'][0]:totals['both_strict_opposed']+=1
        if record['adaptive']['strategic'][1]!=record['blind']['strategic'][1]:totals['receipt_changes_founder_return']+=1
    print(totals)
    Path('continuation.json').write_text(json.dumps(dict(totals=totals,records=rows_out))+'\n')
if __name__=='__main__':main(sys.argv[1])
