"""Find two admissible same-length transcripts with the same compiled service but different revisions."""
from check import *
from inheritance import Scientist
def quick(log):
    n=np.ones(256,int)
    for m,v in log:
        ok=(W&m)==v;n[ok]+=256//int(ok.sum())
    counts=np.rint(2**20*n/n.sum()).astype(int)
    a=Scientist();a.archive={w:int(c) for w,c in enumerate(counts) if c}
    return a
def table(a):
    # Seven bytes via the checked compiler; follow only its seven reachable nodes.
    tr=a.design();sites=[255]*3;pred=[0]*4
    def visit(m,v,left,i):
        _,j,p=tr(m,v,left)
        if j<0:
            pred[i*2**left:(i+1)*2**left]=[p]*2**left;return
        sites[(1<<(2-left))-1+i]=j;b=1<<j
        visit(m|b,v,left-1,i*2);visit(m|b,v|b,left-1,i*2+1)
    visit(0,0,2,0);return bytes(sites+pred)
def main():
    d=json.loads((HERE.parent/'cycle-288/results.json').read_text());prior=d['stages'][-1]['log']
    for br in [b for b in d['fresh'] if b['method']=='uniform_completion']:
        old=prior+br['log'];orig=table(quick(old))
        for trial in np.flatnonzero(exact_physical_weights()):
            # Compare two possible fully mapped, explicitly requested validation
            # specimens appended after the common genuine field commission.
            h1=old+[[255,int(trial)]];base=table(quick(h1))
            for other in np.flatnonzero(exact_physical_weights()):
                if other<=trial:continue
                h2=old+[[255,int(other)]]
                if table(quick(h2))!=base:continue
                for nextw in np.flatnonzero(exact_physical_weights()):
                    new=[[255,int(nextw)]]
                    a,b=quick(h1+new),quick(h2+new)
                    u,v=table(a),table(b)
                    if u==v:continue
                    assert compile_table(quick(h1))==compile_table(quick(h2))==base
                    assert compile_table(a)==u and compile_table(b)==v
                    return dict(seed=br['seed'],alternative_validations=[int(trial),int(other)],further_specimen=int(nextw),
                                initial=base.hex(),subsequent=[u.hex(),v.hex()])
if __name__=='__main__':
    w=main();assert w
    print(w);(HERE/'revision.json').write_text(json.dumps(w,indent=2)+'\n')
