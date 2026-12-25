"""Reserve storage before seeing the outcomes, and value optional direct revisions."""
from itertools import product
from fractions import Fraction as F
import json
from revision import station,climate,run,add,unit_options

def budget():
    d=station('oxford');ref=climate(d)
    streams=run()['requests'];rows=[]
    for m,seq in enumerate(streams,1):
        if len(seq)<2:continue
        cuts=[sum(d[y,m][1] for y in range(s,s+30))/30 for s in (1961,1981,1991)]
        ext=sorted(d[y,m][1] for y in range(1961,1991))[26]
        worst=[]
        for cs in (cuts,cuts+[ext]):
            sizes=[]
            for flags in product((0,1),repeat=len(seq)):
                cells={(0,)*len(cs)}
                for wet in flags:
                    opts=unit_options(cs,ref[m][1],wet)
                    cells={add(x,v) for x in cells for v in opts}
                sizes.append((len(cells)-1).bit_length())
            worst.append(max(sizes))
        rows.append(worst)
    gains=sorted((max(0,len(s)-1) for s in streams),reverse=True)
    return dict(preallocated_separate_month_bits=[sum(col) for col in zip(*rows)],
                possible_additional_assays=gains,
                direct_three_query_expected_assays=str(12+F(1,4)*sum(gains[:3])))
if __name__=='__main__':print(json.dumps(budget(),indent=2))
