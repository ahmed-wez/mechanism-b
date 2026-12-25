"""Pack a real gate configuration and replay all context and measurement pairs."""
from verify import functions,decode
from experiment import D
import json
rails=[(0,0,0,0),(1,1,1,1),(0,0,1,1),(0,1,0,1)]
def compile_image(i,j):
    ports=functions(i,j)
    extra=sorted(set(ports)-set(rails))
    assert len(extra)<=1
    lut=extra[0] if extra else rails[0]
    pool=rails+[lut]
    bits=sum(b<<k for k,b in enumerate(lut))
    for n,f in enumerate(ports):bits|=pool.index(f)<<(4+3*n)
    return bits.to_bytes(5,'little')
def execute(image,context,world):
    code=int.from_bytes(image,'little')
    def drive(pin,reading):
        selector=(code>>(4+3*pin))&7
        return (0,1,context,reading,(code>>(2*context+reading))&1)[selector]
    k=sum(drive(i,0)<<i for i in range(3))
    assert k==sum(drive(i,1)<<i for i in range(3))
    return k,sum(drive(i+3,(world>>k)&1)<<i for i in range(7))
data=json.loads((D/'results.json').read_text())
images=[]
for r in data['rows']:
    a,b=r['public'],r['other'];variants={}
    for name,j in [('faithful',a),('conditional',b)]:
        img=compile_image(a,j)
        for c,t in enumerate([a,j]):
            k,p=decode(t)
            for w in range(256):assert execute(img,c,w)==(k,p[(w>>k)&1])
        variants[name]=img.hex()
    images.append(variants)
(D/'images.json').write_text(json.dumps(images,indent=2)+'\n')
print(data['reads'], data['new_records'],images)
