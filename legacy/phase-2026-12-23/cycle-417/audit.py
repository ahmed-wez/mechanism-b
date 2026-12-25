from itertools import product
from collections import Counter,defaultdict
def encode(u,v,p):
    clip=lambda a:max(-1,min(1,a))
    return clip(-2*u-v-p),clip(-u-v+2*p)
for support in [(-1,1),(-1,0,1)]:
    groups=defaultdict(list)
    for case in product(support,repeat=3):groups[encode(*case)].append(case)
    print('support',support,'distinct',len(groups),'max colliding cases',max(map(len,groups.values())))
    if len(support)==2:
        assert all(len(cases)==1 for cases in groups.values())
        for policy in ('human','private'):
            total=Counter()
            for (u,v,p), in groups.values():
                act=(v if policy=='human' else p)>0
                total['production']+=1+p*act # 1 for correct new science
                total['adverse']+=int(act and v<0)
            print(policy,dict(total))
