"""Read only benchmark outcome and lineage metadata. No archived model code is run."""
import json,sys,tarfile,hashlib
from pathlib import Path

def objects(text):
    decoder=json.JSONDecoder()
    while text.strip():
        obj,n=decoder.raw_decode(text.lstrip());yield obj;text=text.lstrip()[n:]
def main(path):
    runs={}
    with tarfile.open(path,'r|gz') as tar:
        for item in tar:
            parts=Path(item.name).parts
            if not item.isfile() or parts[-1] not in {'metadata.json','dgm_metadata.jsonl'}:continue
            run=runs.setdefault(parts[1],{'agents':{},'generations':[]})
            text=tar.extractfile(item).read().decode()
            if parts[-1]=='dgm_metadata.jsonl':
                for obj in objects(text):
                    run['generations'].append({k:obj[k] for k in ('generation','archive')})
                continue
            obj=json.loads(text);p=obj.get('overall_performance') or {}
            run['agents'][parts[-2]]=dict(parent=obj.get('parent_commit'),score=p.get('accuracy_score'),
                solved=p.get('total_resolved_ids',[]),failed=p.get('total_unresolved_ids',[]),
                empty=p.get('total_emptypatch_ids',[]),submitted=p.get('total_submitted_instances'))
    print([(k,len(v['generations']),len(v['agents']),list(v['agents'])[-3:]) for k,v in runs.items()])
    Path('ledger.json').write_text(json.dumps(runs,separators=(',',':'))+'\n')
    print('source sha256',hashlib.sha256(Path(path).read_bytes()).hexdigest())
if __name__=='__main__':main(sys.argv[1])
