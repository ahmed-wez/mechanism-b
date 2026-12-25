"""Emit the private founder's specialized, irrevocable eight-report service menu."""
from disclosure import HERE
import json
rows=json.loads((HERE/'results.json').read_text());outputs=[]
for r in rows:
    image=bytearray()
    for j in range(8):
        p=r['plans'][2*j+1];sites=[255]*3;leaves=[0]*4
        def emit(m,v,d,i):
            b,a=p['route'][f'{m},{v}']
            if b<0:
                size=2**(2-d);leaves[i*size:(i+1)*size]=[a]*size
            else:
                sites[(1<<d)-1+i]=b
                for t in range(2):emit(m|1<<b,v|(t<<b),d+1,2*i+t)
        emit(0,0,0,0);rec=bytes(sites+leaves);image.extend(rec)
        for w,answer in enumerate(bytes.fromhex(p['acts'])):
            i=0
            for d in range(2):
                b=rec[(1<<d)-1+i];i=2*i+(0 if b==255 else w>>b&1)
            assert rec[3+i]==answer
    assert len(image)==56
    outputs.append(dict(n=r['n'],paid=r['paid'],menu=image.hex()))
(HERE/'menus.json').write_text(json.dumps(outputs,indent=2)+'\n')
