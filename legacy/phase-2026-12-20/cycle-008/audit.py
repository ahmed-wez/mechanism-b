"""Independent direct decision-tree cost, participation surplus and causal stress tests."""
from field import *
def direct(states,lot):
    if len({decision(v) for v in states})==1:return F(0)
    vals=[]
    for a,b in product(range(3),repeat=2):
        if not 1<=a+b<=2 or len(states[0])==1 and b:continue
        for pad in range(lot):
            bins={}
            for v in states:bins.setdefault(invoice(lot,a*v[0]+b*v[-1]+pad),[]).append(v)
            if len(bins)>1:vals.append(a+b+sum(F(len(sub),len(states))*direct(tuple(sub),lot) for sub in bins.values()))
    return min(vals)
def main():
    res=json.loads((root/'field-results.json').read_text())
    old=json.loads((root/'initial-field-results.json').read_text())
    rows=[];stress=[]
    for g,lot in [(1,1),(2,12),(3,12)]:
        model=tuple(product((2,10),*([(3,9)] if g==3 else [])))
        stages=[r['stages'][g-1] for r in res['cash']['runs']]
        p=stages[0]['method']
        d=direct(model,lot)
        obtained=F(score(p,model,lot)[1],len(model))
        assert d==obtained
        savings=parameters(g)
        S=savings-1
        cash=savings+2+S-4
        safe=savings+S-1
        assert safe-cash==1
        mean=lambda key:sum(s[key] for s in stages)/len(stages)
        rows.append(dict(g=g,pilot_count_one_clean_read=str(d),prior_count=str(F(score(old['cash']['runs'][0]['stages'][g-1]['method'],model,lot)[1],len(model))),
                         private_signal_value=2,net_protected_premium=float(safe-cash),
                         research_cost=mean('cost'),research_work=mean('work'),mean_route=mean('actual_work')))
        harm=lost=hidden=0
        for v in model:
            # Eight units of a long route can fall on recipients outside the billed stock.
            apparent=(2,*v[1:])
            w=Ledger(560);a,q=run_program(w,p,apparent,lot,False)
            truth=(6,*v,v[0]+3)[a]
            hidden+=v[0]-apparent[0]
            harm+=max(0,truth-6)
            lost+=6-min(6,*v)
        stress.append(dict(g=g,mean_unchecked_excess_over_safe_fallback=harm/len(model),
                           mean_saving_forgone_by_abstention=lost/len(model),externalized_load_sum=hidden))
    return dict(designs=rows,stress=stress,comparison=[
        dict(arch=k,terminal=v['terminal'],harm=v['harm'],low=v['low']) for k,v in res.items()])
if __name__=='__main__':
    (root/'audit.json').write_text(json.dumps(main(),indent=2))
