"""Learn accessible-state experiments from live paired responses and compile a child."""
from collections import deque
from itertools import product
from pathlib import Path
import json
A=range(4)
def machine(kind,order=(0,1,2,3)):
    size=2 if kind in ('H','V') else 4
    def delta(s,a):
        u,v=divmod(order[a],2)
        if kind=='H':return s^u
        if kind=='V':return s^v
        return s^(2*u+v)
    def read(s):
        if size==2:return (s,s)
        h,v=divmod(s,2)
        if kind=='private':return h,v
        return (h,h if kind=='scientist_H' else v,v)
    return [[delta(s,a) for a in A] for s in range(size)],[read(s) for s in range(size)]

def episode(M,word):
    tr,out=M;s=0;seq=[tuple(out[0])]
    for a in word:s=tr[s][a];seq.append(tuple(out[s]))
    return seq

def discover(box):
    # A black-box reset and replay oracle. Only public measurements are used as state keys.
    start=box(())[0];access={start:()};pending=deque([start]);observed={};work=0;episodes=0
    while pending:
        obs=pending.popleft()
        for a in A:
            w=access[obs]+(a,);got=box(w)[-1];work+=len(w);episodes+=1
            if got not in access:access[got]=w;pending.append(got)
            observed[obs,a]=got
    states=list(access);index={s:i for i,s in enumerate(states)}
    return ([[index[observed[s,a]] for a in A] for s in states],states),work,episodes

def tour(M):
    tr,_=M;stack=[(0,None)];rem=[list(A) for _ in tr];rev=[]
    while stack:
        s,_=stack[-1]
        if rem[s]:
            a=rem[s].pop();stack.append((tr[s][a],a))
        else:
            _,a=stack.pop()
            if a is not None:rev.append(a)
    word=rev[::-1];s=0;seen=set()
    for a in word:seen.add((s,a));s=tr[s][a]
    assert len(seen)==len(word)==4*len(tr)
    return word

def reconstruct(word,seq):
    states=list(dict.fromkeys(seq));index={s:i for i,s in enumerate(states)}
    tr=[[None]*4 for _ in states]
    for s,a,q in zip(seq,word,seq[1:]):
        i=index[s];j=index[q]
        assert tr[i][a] in (None,j)
        tr[i][a]=j
    assert all(v is not None for row in tr for v in row)
    return tr,states

def equivalent(one,two):
    stack=[(0,0)];seen=set()
    while stack:
        i,j=stack.pop()
        if (i,j) in seen:continue
        seen.add((i,j))
        if tuple(one[1][i])!=tuple(two[1][j]):return False
        stack.extend(zip(one[0][i],two[0][j]))
    return True

def main():
    out={}
    for order in [(0,1,2,3),(1,3,0,2)]:
        for kind in ['H','V','private','scientist_H','scientist_private']:
            M=machine(kind,order);box=lambda w:episode(M,w)
            model,work,episodes=discover(box);w=tour(model);seq=box(w)
            blob=json.dumps(dict(word=w,outputs=seq),separators=(',',':')).encode()
            doc=json.loads(blob)
            child=reconstruct(doc['word'],list(map(tuple,doc['outputs'])))
            assert equivalent(M,child)
            out[str(order)+kind]=dict(word=w,training_work=work,training_episodes=episodes,packet_bytes=len(blob),equivalent=True)
            if kind=='scientist_private' and order[0]==1:Path('child.json').write_text(json.dumps(child))
    Path('teaching.json').write_text(json.dumps(out,indent=2)+'\n')
    print([(k,v['training_work'],len(v['word'])) for k,v in list(out.items())[:5]])
if __name__=='__main__':main()
