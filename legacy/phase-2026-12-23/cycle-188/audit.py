"""Check worst harmful margin, scalar-cost sensitivity and agenda revisions."""
import json
from fractions import Fraction as F
from pathlib import Path
from itertools import product
from reachability import step,masks
from functools import lru_cache
def revised(tree,tables):
    good=correct_t=work=damage=0
    for t,first,last,z in product(range(8),range(3),range(3),range(8)):
        if first==last:continue
        node=tree;l=spent=0
        while node[0]!='answer':
            mode,m,sub=node
            if mode=='ask':obs=int(first==m);spent+=1
            else:
                obs,l=step(t,(t+2)%8,l,(mode,m),True)
                spent+=2 if mode=='optical' else 1
            node=sub[str(obs)]
        guess=node[1];correct_t+=guess==t
        obs=tables[t][z] if l else z
        pool=[zz>>last&1 for zz in range(8) if (tables[guess][zz] if l else zz)==obs]
        answer=int(2*sum(pool)>len(pool))
        good+=guess==t and answer==(z>>last&1)
        work+=spent;damage+=l
    return [good,correct_t,work,damage]

def scalar(c,axes):
    # Independent scalar Bellman. For a hidden equally likely coordinate, localizing a target
    # earns 6 sixths of success if intact, 5 if lost. Track exact cost in units of 1/6.
    @lru_cache(None)
    def opt(pos,lost,b):
        v=max(5 if lost>>i&1 else 6 for i in range(8) if pos>>i&1)
        if len({axes[t] for t in range(8) if pos>>t&1})>1:v=6
        candidate=(F(v),v,0)
        for mode,price in [('optical',2),('contact',1)]:
            if price>b:continue
            for arc in masks(8):
                gr={}
                for t in range(8):
                    if not pos>>t&1:continue
                    o,l=step(t,(t+2)%8,lost>>t&1,(mode,arc),True)
                    pp,ll=gr.get(o,(0,0));gr[o]=(pp|1<<t,ll|l<<t)
                vals=[opt(pp,ll,b-price) for pp,ll in gr.values()]
                reward=sum(row[1] for row in vals)
                work=price*pos.bit_count()+sum(row[2] for row in vals)
                score=(reward-6*c*work,reward,work)
                if score>candidate:candidate=score
        return candidate
    return opt(255,0,4)
def main():
    path=Path('trees.json');trees=json.loads(path.read_text())
    loss={int(k):int(k).bit_count() for k in trees}
    assert all(1<<i in loss for i in range(8))
    # Restricting first-stage mistakes costs >=1/8. Start with the nonzero break-even vs immediate stop,
    # and improve the ratio over *all* strategies until the safe 48/48 policy is optimal.
    tabs=json.loads(Path('learning.json').read_text())['tables']
    axes=[next(j for j in range(3) if all(row[z]==row[z^(1<<j)] for z in range(8))) for row in tabs]
    c=F(7,32);steps=[]
    while True:
        val,g,w=scalar(c,axes);steps.append([str(c),g,w])
        if val<=48-6*c*32:break
        assert w<32
        c=F(48-g,6*(32-w))
    a=json.loads(Path('agenda.json').read_text());tables=json.loads(Path('learning.json').read_text())['tables']
    out={key:revised(a[key]['policies'][0],tables) for key in ['True-True-late','False-True-late']}
    print('critical',c,steps,'revision',out)
    Path('checks.json').write_text(json.dumps(dict(critical_cost=str(c),iterates=steps,revised=out,
                   late_best_damaging_accuracy='47/48'),indent=2)+'\n')
if __name__=='__main__':main()
