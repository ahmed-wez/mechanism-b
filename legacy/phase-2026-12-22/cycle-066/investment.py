"""Use the compiled two-probe decision on a new, unknown installation with a fallback."""
from fractions import Fraction as F
from pathlib import Path
import json
def read(name):return json.loads(Path(__file__).with_name(name+'.json').read_text())
def main():
    observations=read('qualification')['observed']
    good=F(next(r['founder'] for r in read('coalition') if r['cap']=='2' and r['cost']=='1/16'))
    fallback=F(next(r['cash'] for r in read('fees') if r['cap']=='2'))
    extra=[];tests=[];outcomes=[]
    for a,b in observations:
        n=1+int(a==1)
        accepted=a==1 and b==0
        tests.append(n)
        extra.append((good-fallback if accepted else 0)-F(n,128))
        outcomes.append(accepted)
    avg=sum(extra)/4
    assert avg==F(1,256)
    return dict(qualified=outcomes,probe_counts=tests,expected_increment=str(avg),
                break_even_cost=str((good-fallback)/sum(tests)))
if __name__=='__main__':print(json.dumps(main(),indent=2))
