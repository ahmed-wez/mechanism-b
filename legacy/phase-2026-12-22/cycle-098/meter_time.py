"""Compare checking a booked batch against the same cached input and trusting advance bookings."""
from time import perf_counter_ns
from statistics import median
import json
from settlement import read_rows,above

def sample(call):
    values=[]
    for _ in range(21):
        t=perf_counter_ns()
        for _ in range(25):call()
        values.append((perf_counter_ns()-t)/25000)
    return round(median(values),3)
def run():
    records=read_rows('oxford')
    for_rows=tuple(range(1,8))
    def make_batch(): return tuple(above(records,'rain',2022,m,1991)[0] for m in for_rows)
    packet=make_batch()
    def verify():
        return all(bit==int(30*records[2022,m]['rain']>sum(records[y,m]['rain'] for y in range(1991,2021)))
                   for bit,m in zip(packet,for_rows)) and len(packet)==len(for_rows)
    def booked(): return sum(1 for m in for_rows)
    assert verify() and booked()==7
    return dict(seven_deliveries_us=sample(make_batch),checking_seven_us=sample(verify),
                counting_booked_orders_us=sample(booked),batches_per_measurement=25,measurements=21)
if __name__=='__main__':print(json.dumps(run(),indent=2))
