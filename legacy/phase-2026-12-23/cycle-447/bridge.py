"""Replay live physical handoffs and recompile a successor in the destination alphabet."""
from inheritance import parse,matches,HERE
from itertools import product
import json,random
def run():
    t,s,h=parse()
    out=[]
    for seed in (448,449,450):
        rng=random.Random(seed)
        fresh=list(range(64));rng.shuffle(fresh)
        op=list(range(3));rng.shuffle(op)
        u=[[0]*3 for _ in fresh];sig=[0]*64
        for a,b in enumerate(fresh):
            sig[b]=s[a]
            for k in range(3):u[b][op[k]]=fresh[t[a][k]]
        candidates=[f for _,f in matches(t,s,u,sig)]
        assert all(len({f[i] for f in candidates})==4 for i in range(64))
        origins=[13,37,58]
        # Audit every false destination, each position and each possible actual transport.
        checks=0
        for truth in candidates:
            dest=[truth[i] for i in origins]
            for ix,b in product(range(3),range(64)):
                received=dest.copy();received[ix]=b
                fits=[f for f in candidates if sum(f[i]!=v for i,v in zip(origins,received))<=1]
                assert fits==[truth];checks+=1
        # Build child from physical coordinate model and one witnessed handoff;
        # held deployment words are never supplied to compiler.
        truth,=[f for f in candidates if f[13]==fresh[13]]
        inverse={b:a for a,b in enumerate(truth)}
        # A separate retrospective scientific question: what was the unique source
        # state at the end of an intervention? NOT supplied to decision updater.
        dest_labels=[h[inverse[b]] for b in range(64)]
        program=bytes([*sum(u,[]),*sig,*dest_labels,1])
        (HERE/f'child-{seed}.bin').write_bytes(program)
        private=program[:-1]+bytes([0])
        def act(image,k):
            return bool(image[192+k] and not(image[-1] and image[256+k]))
        errors=gain=drift_false_accept=drift_false_block=trials=0
        for start,w in product(range(64),product(range(3),repeat=3)):
            a=start;b=fresh[a]
            for k in w:
                a=t[a][k];b=program[3*b+op[k]]
            assert inverse[b]==a and program[192+b]==s[a]
            expected=bool(s[a] and not h[a])
            choice=act(program,b)
            errors+=choice!=expected;gain+=int(act(private,b))-int(choice)
            # A genuine mandate change within the hidden fourfold orbit, unseen by transport.
            amended=bool(s[a] and not h[t[a][2]])
            drift_false_accept+=choice and not amended
            drift_false_block+=amended and not choice
            trials+=1
        out.append(dict(seed=seed,bridge_fault_checks=checks,transcripts=trials,
                        stable_errors=errors,private_gain=gain,missed_new_protection=drift_false_accept,
                        lost_service_amended=drift_false_block))
    print(json.dumps(out,indent=2))
if __name__=='__main__':run()
