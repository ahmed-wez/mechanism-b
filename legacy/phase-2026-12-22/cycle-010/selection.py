"""Joint scientific, material and ownership experiment. Enumerate allocations."""
from discovery import *
def act(program,kind,related):
    h=forecast(program,1)
    options=[(False,0,0),(True,2-related*h,h-2)]
    key=(lambda a:(-a[2],a[1])) if kind in ('H','C','A') else (lambda a:(a[1],-a[2]))
    return max(options,key=key)[0]
def experiment(arch,late,copy=False,extra=False,confound=False):
    w=Wallet(560);img=None;stages=[];buyer=Wallet(10000)
    if copy:w.pay('outside private copy',20)
    for g in range(1,4):
        net=Workshop(g);w.pay('construction and readback',6)
        if g==2:
            lost=json.loads(img);lost['graph'].pop('root')
            assert 'root' not in lost['graph']
            w.pay('recover independent image',3)
        before=w.n;img,stat=train(net,w,img)
        package=json.loads(json.dumps({'objective':arch,'method':json.loads(img)}))
        h=stat['predicted'][0];science_cost=before-w.n
        kinvalue=F(3,4)
        work=skips=saved=0;expected=F(0)
        for j in range(64):
            k=1+j%4
            fallback=5*k+1
            predicted=forecast(package['method']['graph'],k)
            use=predicted<fallback
            measured=min(predicted,fallback)
            actual=measured+(6*k if confound and g==3 and use else 0)
            # Participant prepays an operating job from its own finite endowment.
            w.pay('paid workshop route and handling',1+measured)
            buyer.pay('accepted output at incumbent cost',1+fallback);w.receive(1+fallback)
            saved+=fallback-actual
            returns=[]
            for owner in range(4):
                related=kinvalue if late else int(owner<3)
                who='cash' if copy else package['objective']
                # Same local policy can be installed by all architectures.
                omit=act(package['method']['graph'],who,related)
                if extra and copy:omit=True
                direct_gain=2*int(omit)
                nursery_loss=h*int(omit and owner<3 and not extra)
                returns.append((direct_gain-nursery_loss,int(omit)))
            if late and not extra:assert len({v[1] for v in returns})==1
            # Pay actual founder's baseline and nursery production costs before
            # returns. The single loss falls on one of four gross 12-unit outputs.
            w.pay('primary stock and nursery operation',6+3)
            w.receive(12+3*12+F(sum(v[0] for v in returns),4))
            expected+=F(sum(v[0] for v in returns),4)
            skips+=F(sum(v[1] for v in returns),4)
            work+=F(sum(v[1] for v in returns),4)*(h-2)
        stages.append(dict(gen=g,study=stat,spent=int(science_cost),excess=float(work),
                           expected_skips=float(skips),extra_fitness=float(expected),productive_savings=saved,
                           expected_closing=float(w.n)))
    if copy:w.receive(29)
    return dict(terminal=float(w.n),expected_prefix_low=float(w.low),
                research_labor=sum(r['study']['labor'] for r in stages),stages=stages)
if __name__=='__main__':
    rows={f'{a}_{r}_{c}':experiment(a,r,c) for a,r,c in product(('H','cash','A','C'),(False,True),(False,True))}
    rows['independent_copy']=experiment('H',True,True,True)
    rows['unreported_work']=experiment('H',True,confound=True)
    (root/'selection.json').write_text(json.dumps(rows,indent=2))
    for key in ['H_True_False','cash_False_False','cash_True_False','cash_True_True','independent_copy','unreported_work']:
        v=rows[key];print(key,v['terminal'],v['expected_prefix_low'],[(s['productive_savings'],s['excess']) for s in v['stages']])
