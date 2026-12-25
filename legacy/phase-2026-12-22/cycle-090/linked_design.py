import json
from assignment import optimize
if __name__=='__main__':print(json.dumps([optimize(r,linked=True) for r in range(6)],indent=2))
