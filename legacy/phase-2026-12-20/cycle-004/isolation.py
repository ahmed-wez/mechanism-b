"""An operational control for persistent location-dependent background use."""
from consequence import *
def run_arm(row,x,bg,bypass):
    primary=32; reserve=32
    primary-=bg
    for dest,n in enumerate(x):
        for _ in range(n):
            for step in range(row[dest]):
                if bypass:reserve-=1
                else:primary-=1
    assert min(primary,reserve)>=0
    tasks=0
    while primary:
        primary-=1;tasks+=1
    return tasks
def main():
    es,_=design();catalog={x:signature(es,x) for x in loads}
    successes=Counter()
    for x in loads:
        y=x[::-1]
        for conditional in (False,True):
            readings=[]
            for k,(a,b) in enumerate(es):
                local=[]
                for v in (a,b):
                    gap=burden(D[v],y)-burden(D[v],x)
                    # Persistent local interference; alternative interference
                    # follows the switch and is absent in the bypass arm.
                    off=run_arm(D[v],x,12+(0 if conditional else gap),True)
                    on=run_arm(D[v],x,12+gap,False)
                    local.append(off-on)
                readings.append(local[0]-local[1]+(5 if k==3 else 0))
            compatible=[q for q,expected in catalog.items() if sum(u!=v for u,v in zip(readings,expected))<=1]
            assert compatible==[y if conditional else x]
            successes['common_background_correct' if not conditional else 'switch_linked_false_profile']+=int(compatible==[x] if not conditional else compatible!=[x])
    return successes
if __name__=='__main__':Path(__file__).with_name('isolation.json').write_text(json.dumps(main(),indent=2))
