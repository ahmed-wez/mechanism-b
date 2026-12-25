# Budget calculation

Additional request: $150 conditional on a free CPU gate and a throughput pilot. Authorized present spending remains $0.

The next CPU screening milestone can be pursued using existing equipment without external funding. The grant applies only to a later compact neural investigator comparison. Model size should begin at 1–3 million parameters, without paid model APIs or a large language model training claim.

Two learning architectures plus one modular baseline, two representation interventions and six seeds give 36 initial runs. A distinct task-family replication adds up to 36 runs. All objectives and readout alternatives should be evaluated from shared scientific checkpoints where possible, rather than charging another full training run per readout.

GPU cap on one RTX 4090, 24 GB:

| Work | Maximum hours |
|---|---:|
| Setup, memory and throughput pilot | 4 |
| Initial comparison, 36 runs at up to one hour | 36 |
| Replication, 36 runs at up to two hours | 72 |
| Evaluation, debugging and recovery | 32 |
| Total | 144 |

144 × $0.89 = $128.16. Planning price from https://www.runpod.io/gpu-models/rtx-4090. This rate was verified against the provider's published page during report preparation. It is not an available capacity reservation.

40 GB persistent storage for one month at a conservative $0.10/GB/month = $4.00. Provider documentation has different rates for volume and network tiers, so the larger of the cited general billing values is budgeted. https://docs.runpod.io/accounts-billing/billing

$128.16 + $4.00 + $17.84 contingency = $150.00. No API charge, separate CPU rental, salary, administration, travel or equipment. Do not double-charge included compute disks. Release intermediate checkpoints locally and delete unnecessary cloud data within the month. Taxes, foreign exchange or transfer fees beyond the contingency require reducing hours rather than exceeding the cap.

GPU runtime is unmeasured. These are maximum allocations, not throughput extrapolations from unrelated CPU experiments. During the four-hour pilot measure wall time, peak memory, steps/sec and total scientific tasks completed. Before using the remaining hours, require a fixed design showing that the remaining jobs and independent replication fit the cap. If that fails, reduce the model and rerun the free benchmark or stop. A grant does not authorize cloud charges in this session.

The selected recent research reports document $0 external spending. No account ledger, credit balance or funding agreement was available for the entire project. Total historical spending and secured funding are unknown. Any verified credit funding this exact experiment must be deducted before submission. The present release used existing local CPU. Exact runtimes for 15 reproduction commands are recorded in reproduction-checks.json, and are not represented as GPU runtime measurements.
