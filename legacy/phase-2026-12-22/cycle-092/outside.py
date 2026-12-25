"""Public service bounty before closing and a copy that can supply the same service."""
from fractions import Fraction as F
import json

bounty = F(1, 2)
high_gain = F(3, 4) + bounty - 1
low_gain = -F(33, 16) + bounty
# In a separating equilibrium the seller chooses 3 after acceptance and 2 after refusal.
profit_accept = 3 * (9 + 1 + F(1, 2)) - 30
profit_refuse = 3 * (9 + F(1, 2)) - 30
assert profit_accept > 0 > profit_refuse
assert high_gain > 0 > low_gain
seller_net = (profit_accept - bounty) / 2
# With free duplicate ordinary service, maximum fee attributable to ordinary service is zero.
# Break-even lab commission conditional on two ready rigs and pro-rata recovery of attempts.
lab_ceiling = F(15, 4) - F(15, 8) - F(7, 16) / F(9, 16)
lab_receipt = F(1, 2) * F(9, 16) * lab_ceiling
assert lab_receipt < seller_net < F(3, 4)
print(json.dumps({k: str(v) for k, v in dict(high_gain=high_gain, low_deviation=low_gain,
    seller_net=seller_net, known_high_expected_loss_each=F(1,2),
    lab_fee_ceiling=lab_ceiling, lab_receipt_ceiling=lab_receipt).items()}, indent=2))
