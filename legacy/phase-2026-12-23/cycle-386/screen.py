from access import *
def value(v,w):
    return v[0]+v[1]+w*v[2]
def mean(obj,reg,timed):
    return mix([(F(1,14),run(prior,p,2,obj,reg,timed)[0]) for p in panels])
for timed in (False,True):
    for label,w in [('private',0),('weak',F(1,4))]:
        v=mean(label,'voluntary',timed);b=mean(label,'outside',timed)
        access_gain=value(v,w)-value(b,w)
        honor=access_gain+w-F(1,8)
        print(timed,label,'research gain',access_gain,'net value of honoring',honor,
              'owner gain after access',v[2]-b[2],'shared prediction gain',v[1]-b[1])
