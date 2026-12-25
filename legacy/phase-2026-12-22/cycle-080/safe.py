"""Value of a deferred outcome under a pathwise prohibition on premature trials."""
import json
from succession import planner,W
def run():
    safe=planner(True,False,safe=True);blind=planner(False,False,safe=True)
    lab=planner(True,False,lab=True,safe=True)
    rec=[]
    for h in (1,2,4,8):
        assert safe(h,W)==blind(h,W)
        rec.append(dict(orders=h,service=str(safe(h,W)),without_labels=str(blind(h,W)),
                        adaptive_lab=str(lab(h,W))))
    return rec
if __name__=='__main__':print(json.dumps(run(),indent=2))
