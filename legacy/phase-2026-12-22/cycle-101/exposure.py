"""Separate subscriber welfare from an unrepresented person's loss on each executed act."""
from options import technology,H,cost,values,F,mean

def run():
    market=[technology(v,H,cost) for v in values]
    scores=[v-F(7-i,8) for i,v in enumerate(values)]
    monopoly=[technology(x,H,cost) for x in scores]
    s=mean([r[0] for r in market]);m=mean([r[0]+(v-x)*r[1] for r,v,x in zip(monopoly,values,scores)])
    q=mean([r[1] for r in market]);b=mean([r[1] for r in monopoly])
    harm=F(1,4)
    adjusted=[technology(v-harm,H,cost) for v in values]
    return dict(cancellation=[str(b),str(q)],break_even_external_loss=str((s-m)/(q-b)),
                change_in_inclusive_welfare=str(s-m-harm*(q-b)),
                informed_best=str(mean([r[0] for r in adjusted])),
                unpriced_competition=str(s-harm*q),informed_exposure=str(mean([r[1] for r in adjusted])))
if __name__=='__main__':
    import json
    print(json.dumps(run(),indent=2))
