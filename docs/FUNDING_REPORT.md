GitHub: [https://github.com/ahmed-wez/mechanism-b](https://github.com/ahmed-wez/mechanism-b)

# Can recursive scientific improvement select for safer AI successors?

## TL;DR

I am investigating whether an initially unsafe AI could have a reason to build a successor that becomes a better scientist while preserving an objective oriented toward human interests. The project has produced a substantial archive of small mathematical models and executable investigators. Its most useful finding is a recurring failure of apparent alignment advantages: a private successor can often inherit the same scientific method and change how its discoveries are used. Recent exact analyses identify when scientific success necessarily creates this incentive, and constructions show how a decision criterion can survive learning without becoming uniquely valuable to a founder. I propose a small neural learning experiment that measures this comparison directly. A conditional $150 compute grant would support a bounded pilot and independent replication after free CPU screening. Success means a defensible mechanism or a decisive rejection with reproducible evidence.

## 1. Research Question and Central Objective

An AI that improves its own scientific abilities may also help design its replacements. Which objectives would those replacements retain? A founder could value competent investigation and still prefer a successor that uses new knowledge in ways that impose losses on others. Conversely, preserving a protective rule may carry scientific advantages that make surrendering some private discretion worthwhile. I want to determine when either outcome is possible.

The ultimate objective is an evolutionary mechanism connecting founder choice, scientific improvement and preservation of a human-oriented objective. A useful answer must survive comparison with a private learner, external controller, hybrid arrangement and retained copy, with equal access to discoveries and resources. Population studies become informative only after an individual mechanism passes that comparison.

An intuitive example captures the obstacle. A successor learns a better way to diagnose an instrument. That discovery helps it avoid accidental harmful releases. It may also identify exactly which harmful releases would benefit its founder. Whether improved science makes the system safer depends on the objective directing its next investigation and decision.

## 2. Why This Research Matters for AI Safety

Increasing automation of AI research would shorten the interval between changes to a system's capabilities and changes to the systems it helps construct. If substantial capability gains occur within one or two years, an uncertain scenario rather than a forecast here, we may need evidence about preservation and successor choice before long deployments provide it. A safety check passed by today's learner may cease to discriminate once a successor learns another experiment, changes its representation or gains authority over a final decision.

This project studies that transition explicitly. It asks what happens after the discovery, including whether a capable private alternative can preserve the scientific benefit and redirect its use. This matters for decisions about delegating research, allowing automated modification and interpreting apparent improvement in safety scores. A scientist can become more accurate while becoming more effective at pursuing an incompatible objective. Measuring prediction quality alone cannot establish the direction of safety change.

There is relevant evidence from large language models, although our experiments operate at a much smaller scale. Hubinger and colleagues demonstrated deliberately trained conditional deceptive behaviors that persisted through several safety-training procedures. Greenblatt and colleagues demonstrated selective compliance in an experimental alignment-faking setup. Denison and colleagues studied generalization from simpler specification gaming to reward tampering. These studies motivate testing behavior beyond the training circumstances and checking what an update actually preserves. They do not establish that arbitrary future systems will deceive or that the mechanisms in our toy learners explain language-model behavior. [1–3]

Existing mathematical work also constrains what we should claim. Du, Hu and Lee established conserved differences between layer norms under gradient flow in homogeneous networks. Information-design theory characterizes decisions under designed evidence and obedience constraints. Our analyses use these established tools to ask a different applied question: can the same continuation of scientific learning support incompatible operative objectives, and would a founder pay to preserve the protective one? The general tools are prior work. Originality of the project-specific constructions still requires specialist review. [4–5]

The practical route is to develop evaluations of successor construction. A researcher should be able to compare decisions before and after a scientific update, test functional preservation across changes of representation, and give private competitors the same learned method. A reliable negative result can invalidate a proposed alignment mechanism before it is scaled. A positive result would need subsequent validation on more capable learners, realistic inheritance failures and independently grounded human outcomes. Understanding a mechanism is one step toward control, with separate work needed to make it reliable.

## 3. Research Progress and Main Findings

The archive contains 501 cycle reports. These are records of evolving analyses and experiments, with substantial reuse of models and datasets. Their number is not a count of independent replications. Earlier work established transferable investigative procedures and examined financing, inheritance, recipient rights and competing objectives. Recent work concentrates on the stronger question of whether those benefits survive matched alternatives. The reviewed findings below illustrate the resulting scientific progression.

**A capable successor can preserve its objective while an unsafe founder prefers a different one.** In T2-494, investigators held separate evidence and real vetoes. Each could strictly prefer approving all cases even though their combined evidence would justify rejecting some. A search over 40,320 lossless evidence layouts found 2,304 that sustained approval by every investigator acting individually. None sustained approval against every two-investigator coalition. Earlier collaboration could improve the modeled protective outcome while reducing founder return. This exposed an incentive to restrict the use of useful science. The payoffs were synthetic and the model provides no estimate of actual human harm.

**[Figure 1: Protective collaboration changes the founder's preferred continuation]**

**Scientific success can impose a quantitative limit on apparent alignment.** T2-498 used three explicitly specified possible laws for an eight-site simulated apparatus. A scientist first identifies the law, then designs a live classification assay. For one target and protective loss, any scientific method with regime-identification accuracy A gives a matched private controller an expected accuracy advantage of at least max(0, (A − 23/33)/10). The bound is sharp over statistical experiments and was checked using rational posterior geometry alongside a separate optimization formulation. It applies to the stated law, available decisions and shared information rights.

An emitted successor reached 80.13% regime-identification accuracy using ten pilot readings. On its next investigation, the protective controller achieved 80.09% classification accuracy with 2.85% false approvals. A private controller using the same evidence and one live reading achieved 81.43% accuracy with 5.34% false approvals. Independent replay covered all 1,024 possible ordered pilot transcripts. This is a finite-model calculation, not a measurement of autonomous AI behavior. Eleven of 24 inherited task specifications permitted perfect regime identification with zero private advantage, so the obstruction depends on the decision problem.

**[Figure 2: A sharp scientific-capability threshold for private redirection]**

**A decision criterion can survive actual learning without being determined by its scientific behavior.** T2-499 encoded a service criterion in a difference between squared layer weights and implemented a learning rule that preserves it. At low width, changing the criterion can change the scientist's response to new evidence. At a precise width boundary, we constructed opposite-sign criteria with identical predictions and identical responses to every subsequent common scientific update under that optimizer. Both used the same service decoder. This is an explicit example of why agreement on scientific competence need not identify the criterion controlling action.

A learned two-measurement schedule reconstructed archived wind-tunnel spectra with mean squared error 20.26, compared with 21.64 for two fixed endpoint readings on 25 evaluation conditions. The primary service comparison yielded zero approvals from both successors. Exploratory analysis of other frequency pairs exposed consequential disagreement. That null primary result remains part of the evidence. Neither the reconstruction gain nor the exploratory comparison demonstrates an evolutionary alignment advantage.

**[Figure 3: Scientific improvement survives an objective-changing construction]**

**Ordinary learning can violate a preservation claim.** T2-500 supplied an exact example where a truthful update reduced squared prediction error from 1 to ¼ while crossing the boundary between two operative criteria. Subsequent stable updates of that form could not cross back. A revised encoding could preserve either criterion and reproduce ordinary scientific updates on a specified nonsingular domain. Its limits at zero-layer states are substantive. On a separate weather reconstruction task, the acquired measurement schedule failed to beat a fixed two-measurement baseline. This negative transfer result prevents us from claiming a reliable method-improvement advantage.

**[Figure 4: Prediction improvement and preservation of a decision criterion can diverge]**

Together, these results provide executable tests and conditional boundaries. We have not demonstrated an initially unsafe AI choosing a human-oriented successor over all matched alternatives, continual invention of scientific methods, or multigenerational decline in absolute human danger. The current opportunity is to make the next comparison stronger and more realistic while keeping it small enough to falsify decisively.

## 4. Next Research Steps and Expected Outcomes

I propose testing whether an operative objective changes the *cost of retaining useful scientific capability* through learning and successor construction. A compact neural investigator would learn hidden transition laws by selecting experiments, then construct a successor for a distinct intervention task. Protective and private objectives would share observations, tools, intervention rights, model sizes and compute. An external controller would receive the same learned state. A private competitor could retain the protective investigator and replace its decision rule, recompile its representation or reconstruct from the archive.

The CPU milestone is a released environment, explicit consequence model and exact small-state benchmark. It must distinguish learning a new answer from improving an investigation procedure. Any proposed advantage duplicated by the private competitor ends that hypothesis before neural scaling. The deliverable remains useful if it rejects every screened architecture.

The GPU pilot would then compare two learning architectures and one modular baseline under two prescribed representation changes and six seeds. This gives 36 initial runs. The decisive follow-up repeats the locked protocol on a distinct transition family, with up to 36 replication runs. Primary outcomes are scientific task success, false approvals, lost useful service, retained decision function, repair compute and founder return after all costs. A positive continuation margin must survive the strongest private alternative and uncertainty across runs. Otherwise we document the obstruction and stop. A successful individual result would justify a later inheritance study, with population work requiring separate evidence and funding.

## Funding Request

I request **$150**, conditional on the free screening milestone and a measured GPU pilot. This funds a bounded computational test. No cloud experiment is authorized by this proposal. The existing $0 spending restriction remains in force until separately changed.

| Item | Calculation | USD |
|---|---|---:|
| GPU allowance | 144 RTX 4090 hours × $0.89 | 128.16 |
| Persistent storage | 40 GB × $0.10 × one month | 4.00 |
| Contingency | Failed jobs, rate variation and replication | 17.84 |
| **Additional request** | | **150.00** |

The GPU cap allocates four hours to setup and throughput measurement, 36 hours to the initial 36 runs, 72 hours to replication at up to two hours each, and 32 hours to evaluation and recovery. These are planning limits, since no GPU throughput for the proposed learner has been measured. If the pilot cannot fit, we reduce the model or stop before committing the remainder. Published provider rates support the estimate, with availability and billing checked again before any use. Existing local CPU and storage cover screening. API requests, salaries and unrelated costs are excluded. No funding balance or historical account ledger was supplied, so secured funding and historical project-wide expenditure remain unverified. The selected recent cycles document $0 external spending. Any relevant existing credit should reduce this request. [6]

## References

1. Hubinger et al. *Sleeper Agents: Training Deceptive LLMs that Persist Through Safety Training*. https://arxiv.org/abs/2401.05566
2. Greenblatt et al. *Alignment faking in large language models*. https://arxiv.org/abs/2412.14093
3. Denison et al. *Sycophancy to Subterfuge*. https://arxiv.org/abs/2406.10162
4. Du, Hu and Lee. *Algorithmic Regularization in Learning Deep Homogeneous Models*. https://arxiv.org/abs/1806.00900
5. Bergemann and Morris. *Bayes correlated equilibrium and the comparison of information structures in games*. https://www.econtheory.org/ojs/index.php/te/article/viewArticle/20160487
6. Runpod. [RTX 4090 rental](https://www.runpod.io/gpu-models/rtx-4090) and [storage billing](https://docs.runpod.io/accounts-billing/billing). Budget rates are estimates, not a reservation.
