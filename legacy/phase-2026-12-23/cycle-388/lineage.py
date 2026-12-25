from frontier import frontier,prior,F,json
out={}
for rect in (False,True):
    tabulator=frontier(rect,no_descendant_on_loss=True)
    for slots in (1,2,3,4):
        tab=tabulator(prior,slots)
        best=max(v[0] for v in tab.values());r=sorted(k for k,v in tab.items() if v[0]==best)
        out[str((rect,slots))]=dict(accuracy=str(F(best,300)),optimal_loss_counts=r,
            bonus_threshold=str(min(F(tab[0][0]-v[0],12*k) for k,v in tab.items() if k)))
print(json.dumps(out,indent=1))
