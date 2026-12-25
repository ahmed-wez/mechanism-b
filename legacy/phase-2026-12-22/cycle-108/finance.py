"""Compute the liquidity frontier and audit guarantees for private and external purchase."""
from invest import candidates,F,RANKS
import json

def run():
    tables=candidates();dp={0:(F(0),[],0)}
    for menus in tables:
        new={};base=menus[0]
        for used,(gross,old,hits) in dp.items():
            for r in menus:
                width=used+r['bits']-base['bits']
                gain=gross+r['forecast']-base['forecast']
                if width not in new or gain>new[width][0]:
                    new[width]=(gain,old+[r['extra']],hits+r['hit'])
        dp=new
    rows=[]
    for cash in (F(0),F(1,2),F(1),F(5,4),F(2)):
        # Strictly exceed rival's offer. Unit margin can be arbitrarily small.
        possible=[i for i,(v,_,_) in dp.items() if i==0 or i/ F(8)<min(cash,v)]
        # Zero-extra-bit changes can be strictly purchased for any positive payment.
        if cash==0:
            rows.append(dict(cash=cash,bits=0,certified=sum(v[0]['hit'] for v in tables),
                             surplus=0));continue
        width=max(possible,key=lambda i:(dp[i][0]-F(i,8),-i))
        v,menu,hits=dp[width]
        rows.append(dict(cash=cash,bits=width,certified=hits,surplus=v-F(width,8)))
    return dict(frontier=rows,legacy=sum(v[0]['bits'] for v in tables),
                all_ranks=sum(v[-1]['bits'] for v in tables))
if __name__=='__main__': print(json.dumps(run(),indent=2,default=str))
