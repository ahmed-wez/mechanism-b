"""Run the inherited dispatcher with comparison answers and no parental weight."""
from successor import ROOT,json,F,schedule
from bisect import bisect_left

def ask_references(w,cuts):
    lo,hi=0,len(cuts);answers=[]
    while lo<hi:
        mid=(lo+hi)//2;vote=w>cuts[mid];answers.append(int(vote))
        if vote:lo=mid+1
        else:hi=mid
    return answers

def decode(answers,cuts):
    lo,hi=0,len(cuts)
    for vote in answers:
        assert lo<hi
        mid=(lo+hi)//2
        if vote:lo=mid+1
        else:hi=mid
    assert lo==hi
    return lo

def main():
    data=json.loads((ROOT/'transfer.json').read_text())
    current=list(map(F,data['breaks_new']));old=list(map(F,data['breaks_old']))
    packets={}
    for w in (3,5):
        a=ask_references(w,old);i=decode(a,old)
        left=old[i-1] if i else F(1);right=old[i] if i<len(old) else None
        relevant=[t for t in current if left<t and (right is None or t<right)]
        packets[str(w)]=[a,ask_references(w,relevant)]
    path=ROOT/'handoff.json';path.write_text(json.dumps(list(packets.values())))
    deployed=[]
    for a,b in json.loads(path.read_text()):
        i=decode(a,old);left=old[i-1] if i else F(1);right=old[i] if i<len(old) else None
        relevant=[t for t in current if left<t and (right is None or t<right)]
        j=decode(b,relevant);lower=left if j==0 else relevant[j-1]
        upper=relevant[j] if j<len(relevant) else right
        representative=lower+1 if upper is None else (lower+upper)/2
        deployed.append([schedule(F(d[0]),F(c[0]),representative) for _,d,c in data['probe_plans']])
    for w,plan in zip((3,5),deployed):
        assert plan==[schedule(F(d[0]),F(c[0]),w) for _,d,c in data['probe_plans']]
    print('Both serialized answer packets reproduced all 16 assignments.',list(packets.values()))
if __name__=='__main__':main()
