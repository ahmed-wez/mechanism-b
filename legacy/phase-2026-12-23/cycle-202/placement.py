"""Run the command source and locally delegated instrument in separate processes."""
import multiprocessing as mp
from itertools import product
import os,json,struct
from pathlib import Path
from protocols import options,seeds,step
def instrument(pipe,mode):
    # Inference has no direct access to the remote list of directives.
    for trial in range(128):
        history=seeds;replies=[]
        for q in range(5,12):
            pair=options(q,history)
            if mode=='push':b=pipe.recv_bytes()[0]
            elif pair[0]!=pair[1]:
                pipe.send_bytes(bytes([q]));b=pipe.recv_bytes()[0]
            else:b=0
            event=pair[b];replies.append(event);history=step(history,event)
        # Separate verification framing; never used to choose a directive.
        pipe.send_bytes(b'V'+struct.pack('!7d',*[v if v is not None else -1.0 for v in replies]))
    pipe.close()
def execute(mode):
    ctx=mp.get_context('spawn');a,b=ctx.Pipe();child=ctx.Process(target=instrument,args=(b,mode));child.start();b.close()
    truth=json.loads(Path('traces.json').read_text())['worlds'];up=down=0
    for bits in product(range(2),repeat=7):
        if mode=='push':
            for bit in bits:a.send_bytes(bytes([bit]));down+=1
        while True:
            message=a.recv_bytes()
            if message[:1]==b'V':break
            assert mode=='pull' and len(message)==1;up+=1
            a.send_bytes(bytes([bits[message[0]-5]]));down+=1
        values=[None if v==-1 else v for v in struct.unpack('!7d',message[1:])]
        assert truth[''.join(map(str,bits))]['reports']==values
    child.join();assert child.exitcode==0;a.close()
    return dict(uplink_payload=up,downlink_payload=down,verification_payload=128*57,decisions=896)
if __name__=='__main__':
    r={k:execute(k) for k in ['push','pull']};print(r);Path('placement.json').write_text(json.dumps(r,indent=2)+'\n')
