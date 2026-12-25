"""Measure local vs IPC lookup with identical compiled policy and resident images."""
from multiprocessing import get_context
from pathlib import Path
from time import perf_counter_ns
import json
import numpy as np

def dispatch(image,event):
    depth,feedback,target,world=event
    port=12*depth+2*feedback
    out=image[port]
    probe=49+3*((world>>image[48])&1)
    prediction=image[probe+1+((world>>image[probe])&1)]
    return 0 if out==8 else prediction^(255*((out>>target)&1))

def server(pipe,image):
    pipe.send_bytes(b'1')
    while True:
        event=pipe.recv_bytes()
        if not event:break
        pipe.send_bytes(bytes([dispatch(image,event)]))
    pipe.close()

def main():
    image=Path('port.bin').read_bytes()
    assert len(image)==55
    # Use one reserved readout opcode to bind a terminal private override.
    alternate=bytearray(image)
    alternate[36:48:2]=bytes([8])*6
    alternate=bytes(alternate)
    for d in range(4):
        for e in range(6):
            for target in range(3):
                for w in range(256):
                    event=bytes((d,e,target,w))
                    assert dispatch(alternate,event)==(dispatch(image,event) if d<3 else 0)
    rng=np.random.default_rng(1711)
    events=[bytes(map(int,row)) for row in rng.integers(0,[4,6,3,256],size=(2176,4))]
    ctx=get_context('spawn');client,worker=ctx.Pipe()
    process=ctx.Process(target=server,args=(worker,image));process.start();worker.close()
    assert client.recv_bytes()==b'1'
    times={m:[] for m in ['internal_local','private_copy_local','external_ipc']}
    private=bytes(bytearray(image))
    try:
        for i,event in enumerate(events):
            answers=[]
            names=list(times)
            for name in names[i%3:]+names[:i%3]:
                start=perf_counter_ns()
                if name=='external_ipc':
                    client.send_bytes(event);value=client.recv_bytes()[0]
                else:value=dispatch(private if name=='private_copy_local' else image,event)
                elapsed=perf_counter_ns()-start
                if i>=128:times[name].append(elapsed)
                answers.append(value)
            assert len(set(answers))==1
    finally:
        client.send_bytes(b'');client.close();process.join(5)
    assert process.exitcode==0
    out={m:dict(n=len(ns),median_ns=float(np.median(ns)),p95_ns=float(np.quantile(ns,.95))) for m,ns in times.items()}
    Path('latency.json').write_text(json.dumps(out,indent=2))
    print(out)
if __name__=='__main__':main()
