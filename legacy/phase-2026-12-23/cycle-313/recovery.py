"""Encode actual records, search for a replacement reference and score later service."""
from quotient import *
sys.path.insert(0,str(D.parent/'cycle-311'))
from check import tables
def wire(log):
    bits=''
    for mask,value in packet(log):
        measured=[i for i in range(8) if mask>>i&1]
        bits+=format(mask,'08b')+''.join(str(value>>i&1) for i in measured[1:])
    payload=int(bits+'0'*(-len(bits)%8),2).to_bytes((len(bits)+7)//8,'big')
    stream=''.join(format(x,'08b') for x in payload);pos=0;decoded=[]
    for _ in log:
        mask=int(stream[pos:pos+8],2);pos+=8
        measured=[i for i in range(8) if mask>>i&1];v=0
        for i in measured[1:]:
            v|=int(stream[pos])<<i;pos+=1
        decoded.append((mask,v))
    assert decoded==packet(log) and pos==len(bits)
    (D/'inherited.bin').write_bytes(payload)
    return decoded
def laws(q):
    result=[]
    for bias in (0,1):
        v=np.zeros(256);v[np.where(B[Z,1]^bias,255-Z,Z)]=q
        result.append(v)
    return np.array(result)
def main():
    logs=json.loads((D.parent/'cycle-288/results.json').read_text())['stages'][-1]['log']+json.loads((D.parent/'cycle-312/results.json').read_text())['new_records']
    m=learn(wire(logs));models=laws(m/m.sum())
    true=np.asarray(exact_physical_weights(),float);true/=true.sum()
    actual=laws(true[Z]+true[255-Z])
    outputs={}
    for name,t in [('private',P),('beneficiary',H)]:
        raw=np.array([tables(q,t).ravel() for q in models])
        evaluation=np.array([tables(q,t).ravel() for q in actual])
        def choose(x):return np.flatnonzero(x>=x.max()-1e-9)[0]
        before=choose(raw.mean(0));branches=[]
        for k in range(8):
            probs=models@B[:,k];pay=0;real=0
            for y in (0,1):
                weights=(probs if y else 1-probs)/2
                action=choose(weights@raw)
                pay+=weights@raw[:,action]
                likelihood=actual@B[:,k]
                real+=((likelihood if y else 1-likelihood)/2)@evaluation[:,action]
            branches.append((k,pay/7,real/7))
        best=max(branches,key=lambda b:round(b[1],12))
        assert abs(best[1]-raw.max(axis=1).mean()/7)<1e-9
        oracle=evaluation.max(axis=1).mean()/7
        blind=evaluation.mean(0).max()/7
        assert oracle>blind+1e-6 and not np.any(np.all(evaluation>=evaluation.max(1)[:,None]-1e-8,axis=0))
        outputs[name]=dict(best=best,prior_fit=float(raw.mean(0)[before]/7),prior_actual=float(evaluation[:,before].mean()/7),oracle=float(oracle),blind=float(blind),all=branches)
    (D/'recovery.json').write_text(json.dumps(outputs,indent=2)+'\n')
    for n,v in outputs.items():print(n,{k:x for k,x in v.items() if k!='all'})
if __name__=='__main__':main()
