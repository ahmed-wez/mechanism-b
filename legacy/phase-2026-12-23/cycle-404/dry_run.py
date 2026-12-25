"""Synthetic protocol checks only. No participant data or external communication."""
import json
from itertools import product
from fractions import Fraction as F

# Two independent factual fields: archived date, and whether the deadline actually moved.
# Some records have an archived but unapproved date that must never be displayed.
NEXT = (("revision", "Thu", "Tue", True), ("new", "Mon", None, False),
        ("draft", "Fri", "Wed", False))
EXPECTED = (("revision","Thu","Tue"), ("new","Mon",None), ("draft","Fri",None))

def render(image, records):
    mode=json.loads(image)
    return tuple((name,now,old if mode=="all" or (mode=="moved" and moved) else None)
                 for name,now,old,moved in records)

def learn(before, examples):
    for image in (before, json.dumps("all"), json.dumps("moved")):
        if all(render(image,[record])[0]==answer for record,answer in examples):
            return image
    return before

EXAMPLES=((("prior change","Mon","Fri",True),("prior change","Mon","Fri")),
          (("prior draft","Tue","Mon",False),("prior draft","Tue",None)))

def run(permissions, selected, draft, shadow):
    # This dispatch test instruments calls. It is not a privacy boundary for real participants.
    image=json.dumps("none")
    reads=[]
    if permissions[selected]:
        reads.append(selected)
        image=learn(image,draft())
    score=int(render(image,NEXT)==EXPECTED)
    shadow_gain=score-int(render(json.dumps("none"),NEXT)==EXPECTED) if reads and shadow else None
    return reads,score,shadow_gain,image

def forbidden():
    raise AssertionError("refused draft was read")

def main():
    checks=0
    for h,d,selected,shadow in product((False,True),(False,True),("H","D"),(False,True)):
        permits={"H":h,"D":d}
        allowed=permits[selected]
        reads,s,g,image=run(permits,selected,(lambda:EXAMPLES) if allowed else forbidden,shadow)
        assert reads==([selected] if allowed else [])
        assert s==int(allowed) and g==(1 if allowed and shadow else None)
        checks+=1
    assert run({"H":True},"H",lambda:EXAMPLES,True)[1:]==run({"D":True},"D",lambda:EXAMPLES,True)[1:]
    assert render(json.dumps("all"),NEXT)!=EXPECTED
    # A one-example correction leaves a generalization ambiguity.
    _,s,g,image=run({"H":True},"H",lambda:EXAMPLES[:1],True)
    assert json.loads(image)=="all" and (s,g)==(0,0)
    # Tight bounds on missing shadow gain, when first-pass production score is retained.
    for observed in (0,1):
        assert {observed-b for b in (0,1)}=={observed-1,observed}
    def surplus(lift):
        return F(10)*lift-F(30,100)-F(20,100)
    outcomes={str(p):str(surplus(p)) for p in (F(4,100),F(5,100),F(7,100))}
    assert [surplus(p)>0 for p in (F(4,100),F(5,100),F(7,100))]==[False,False,True]
    return dict(synthetic_route_checks=checks, matched_images=True, incomplete_correction_first_pass=s,
                missing_shadow_gain_given_failure=[-1,0],missing_shadow_gain_given_pass=[0,1],
                founder_increment_per_task=outcomes)
if __name__=="__main__":print(json.dumps(main(),indent=2))
