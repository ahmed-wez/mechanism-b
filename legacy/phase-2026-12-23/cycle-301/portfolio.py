"""Which threshold rules actually require switching, on reachable panel states?"""
from tails import *

def audit(weights):
    incompatible = 0
    first = None
    signatures = {}
    stream = []
    expected = []
    for idx, ids in enumerate(panels):
        hist = np.array([[sum(int(weights[w]) for w in ids if correct[0][a,w]==s)
                          for s in range(8)] for a in actions])
        tails = hist[:,::-1].cumsum(axis=1)[:,::-1][:,1:]
        best = tails.max(axis=0)
        optimal = tails==best
        human_score = correct[1][:,ids] @ weights[ids]
        signature = tuple(int(np.argmax(np.where(optimal[:,k],human_score,-1))) for k in range(7))
        stream.append(signatures.setdefault(signature,len(signatures)))
        expected.append(signature)
        if not optimal.all(axis=1).any():
            incompatible+=1
            if first is None:
                worst=(best-tails).max(axis=1)
                first=dict(index=idx, min_worst_regret=str(Fraction(int(worst.min()),int(weights[ids].sum()))))
    table = bytes(x for signature in signatures for x in signature)
    decoder_bits = max(1,(len(signatures)-1).bit_length())
    packed = sum(label << (i*decoder_bits) for i,label in enumerate(stream))
    payload = packed.to_bytes((len(stream)*decoder_bits+7)//8,"little")
    restored = int.from_bytes(payload,"little")
    for i,row in enumerate(expected):
        label = (restored >> (i*decoder_bits)) & ((1<<decoder_bits)-1)
        assert tuple(table[7*label:7*label+7]) == row
    return dict(table_bytes=len(table), panel_index_bytes=len(payload), incompatible=incompatible,first=first,unique_action_signatures=len(signatures))

records=json.loads((HERE.parent/'cycle-296/results.json').read_text())
out={r['n']:audit(np.array(r['model'])) for r in records if r['paid']==0}
print(out)
(HERE/'portfolio.json').write_text(json.dumps(out,indent=2)+'\n')
