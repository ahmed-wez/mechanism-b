"""A matched objective memory as side information, with science using all packet bits."""
from shared import *
from scipy.optimize import brentq
def assess(reliability):
    scores=np.zeros((2,2));c=[0,7,0,7]
    for v in (0,1):
        chan=np.repeat(np.where(np.arange(2)==v,reliability,1-reliability),2)
        for vec in noise[c].T:
            weights=vec*chan;_,_,plans=receiver(tuple(weights))
            f=weights.reshape(2,2)*fy/512
            h=weights.reshape(2,2)*hy/512
            for i,(grades,physical_score) in enumerate(plans):
                scores[i,0]+=np.trace(f@grades)/2
                scores[i,1]+=h.sum(1)@physical_score/2
    return scores
def main():
    best=max(r['direct'] for r in json.loads((D/'results.json').read_text()))
    threshold=brentq(lambda a:assess(a)[1,0]-best,.5,1)
    answer=dict(no_memory=assess(.5).tolist(),perfect=assess(1).tolist(),threshold=threshold,
                threshold_held=assess(threshold)[1,1],shared_best=best)
    (D/'side.json').write_text(json.dumps(answer,indent=2)+'\n');print(answer)
if __name__=='__main__':main()
