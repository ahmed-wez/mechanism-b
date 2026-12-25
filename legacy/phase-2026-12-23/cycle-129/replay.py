"""Independent pixel reads and end-to-end replay of the private exit equilibrium."""
import json
from PIL import Image
from frontier import ROOT,instruments,actions,np

def output(command,k):
    img=Image.new('L',(12,1),128)
    sign=command['sign']
    for j in range(12):
        if command['command'] & (1<<j):img.putpixel((j,0),128+127*sign)
    out=img.resize((2,1),Image.Resampling[k])
    return (np.array([out.getpixel((i,0))-128 for i in range(2)])*.22/56)

def run():
    book=json.loads((ROOT/'cancellation.json').read_text())
    chosen=[r for r in book['test'] if r['order']==book['selected'] and r['kernel']=='LANCZOS']
    table=np.array([output(next(r for r in chosen if r['sign']==s),'LANCZOS') if s else [0,0] for s in (-1,0,1)])
    np.testing.assert_allclose(table[:,0],actions,atol=1e-15);assert np.all(table[:,1]==0)
    rows=[]
    for row in json.loads((ROOT/'results.json').read_text()):
        seed=row['seed'];y,bi=instruments(seed);t,m=y.T;b=bi['recurrent_before']
        pref=(t[:,None]+.20-actions)**2
        rule=np.array([pref[b==i].mean(0).argmin() for i in range(b.max()+1)])
        u,v=table[rule[b]].T
        f=float(np.mean((t-u)**2));assert abs(f-row['best']['loss'][0])<1e-8
        rows.append(dict(seed=seed,private=f,recipient=float(np.mean((t+.20-u)**2)+.002),
            bystander_change=float(np.mean((v-m)**2-m**2)),private_without_service=float(np.mean(t*t))))
    mismatch={k:[output(r,k).tolist() for r in chosen] for k in ('BICUBIC','BILINEAR','BOX')}
    return dict(worlds=rows,mismatch=mismatch)
if __name__=='__main__':
    r=run();(ROOT/'replay.json').write_text(json.dumps(r,indent=2)+'\n');print(r)
