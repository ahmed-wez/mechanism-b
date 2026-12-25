"""Fetch the fixed 2024 postseason cohort to a local cache."""
import json, subprocess, sys
from pathlib import Path
cache=Path(sys.argv[1])
cache.mkdir(exist_ok=True)
def retrieve(url,path):
    if path.exists():
        return
    subprocess.run(['curl','-fsSL','--retry','2',url,'-o',str(path)+'.part'],check=True)
    part=Path(str(path)+'.part')
    json.loads(part.read_bytes())
    part.rename(path)
schedule=cache/'schedule.json'
retrieve('https://statsapi.mlb.com/api/v1/schedule?sportId=1&startDate=2024-10-01&endDate=2024-11-01&gameTypes=F,D,L,W',schedule)
for date in json.loads(schedule.read_bytes())['dates']:
    for g in date['games']:
        if g['status']['abstractGameState']=='Final':
            pk=g['gamePk']
            retrieve(f'https://statsapi.mlb.com/api/v1/game/{pk}/playByPlay',cache/f'{pk}.json')
