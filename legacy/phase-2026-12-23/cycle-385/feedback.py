"""Grant a descendant both independently scored service outcomes as additional evidence."""
from founder import *
prior=(1,)*8
first=solve(prior,2,1,2,0,0,True,False)[1]
for k,j,panel,act in product(range(2),range(4),range(1,15),range(2)):
    payable=truth(panel,j)==act
    approved=(truth(panel,j)^k)==act
    assert int(payable!=approved)==k
nexts=[solve((1-k,)*4+(k,)*4,2,1,2,0,0,True,False)[1] for k in range(2)]
print([str(first[i]+sum(v[i] for v in nexts)/2) for i in range(2)])
