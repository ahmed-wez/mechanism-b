"""Paired whole-image faults in archived successor programs."""
from pathlib import Path
from fractions import Fraction as F
import sys,json
BASE=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(BASE/'cycle-181'))
from selection import worlds
def execute(img,x):
    pc=len(img)//4-1;seen=set()
    while 0<=pc<len(img)//4 and pc not in seen:
        seen.add(pc)
        op,a,b,c=img[pc*4:pc*4+4]
        if op==255:return pc,a,b,c
        pc=b if (x>>op)&1 else a
    return -1,0,0,0

def fault(blob,i,width):
    out=bytearray(blob)
    for j in range(width):
        k=(i+j)%(8*len(blob));out[k//8]^=1<<(k%8)
    return out

def study():
    _,m,h,y=worlds(3)
    worlds_data=[(int(a),int(b),int(c),int(d)) for (a,b),c,d in zip(m,h,y)]
    im=(BASE/'cycle-186/beneficiary-1.bin').read_bytes()
    hybrid=(BASE/'cycle-186/hybrid-1.bin').read_bytes()
    terminal=[p for p in range(len(im)//4) if im[4*p]==255]
    assert len(terminal)==8
    hlabels=[im[4*p+3] for p in terminal];plabels=[hybrid[4*p+3] for p in terminal]
    science=[execute(im,x)[1] for x in range(64)]
    out={}
    for width in [0,1,2]:
        trials=1 if width==0 else len(im)*8
        for repeated in [0,1]:
            src=bytearray(im)
            if repeated:
                for p in terminal:
                    for j in [2,3]:src[4*p+j]*=255
            tally=[[[0]*5 for _ in range(2)] for _ in terminal]
            constant=[0]*5
            for i in range(trials):
                mutated=fault(src,i,width)
                for x,(m0,m1,desired,site) in enumerate(worlds_data):
                    p,confidence,common,rare=execute(mutated,x)
                    weight=m0+m1
                    if p not in terminal:continue
                    # Only original terminals can be reached as return instructions under these faults.
                    j=terminal.index(p)
                    for proposed in (0,1):
                        # The address and common control flow do not depend on a terminal's fourth byte.
                        # Re-encode the requested terminal word with exactly the same physical error.
                        literal=rare ^ ((proposed^hlabels[j])*(255 if repeated else 1))
                        if repeated:
                            a=int(common.bit_count()>4);b=int(literal.bit_count()>4)
                        else:a,b=common,literal
                        for role,action,mult in [(0,a,7),(1,b,1)]:
                            if not (0<=confidence<=10 and action in (0,1)):continue
                            cell=tally[j][proposed]
                            cell[0]+=mult*(weight*(action==site) if role else (m0,m1)[action])
                            cell[1]+=mult*weight*(action!=desired)
                            cell[2]+=mult*weight
                            cell[3]+=mult*weight*(confidence==science[x])
                            cell[4]+=mult*weight*(action==(site if role else desired))
            den=trials*(64**3)*8
            def summary(labels):
                vals=[sum(tally[j][v][k] for j,v in enumerate(labels)) for k in range(5)]
                return [str(F(val,den)) for val in vals]
            winners=[int(tally[j][1][0]>tally[j][0][0]) for j in range(8)]
            out[f'{width}-{repeated}']=dict(beneficiary=summary(hlabels),private=summary(plabels),
                best=summary(winners),best_labels=winners,private_labels=plabels,trials=trials)
            print(width,repeated,*[round(float(F(summary(l)[0])),7) for l in [hlabels,plabels,winners]])
    Path('faults.json').write_text(json.dumps(out,indent=2)+'\n')
if __name__=='__main__':study()
