# Project X · Mechanism B

Can an initially unsafe AI prefer constructing a successor that improves its scientific methods and preserves an objective oriented toward human interests?

This repository contains a reviewed reproducibility release supporting the funding report in docs/FUNDING_REPORT.md. The broader project archive contains 501 cycle reports. This release covers selected executable analyses and their dependencies. The legacy directory now stages eligible historical Python sources with their original hashes. These sources have a static syntax and disclosure screen, but their execution and full dependency closure remain unverified. All 1,486 inventoried sources are present. Twenty-one initial screen flags were manually reviewed and cleared. Generic temporary paths identify external inputs that must be supplied. See docs/LEGACY_REVIEW_EXCEPTIONS.json. See the release audit for scope.

The established findings concern finite mathematical models and small scientific learners. They show conditional objective preservation, exact limits on private incentives, and failures of apparent scientific advantages. No experiment establishes the complete Mechanism B objective, a human welfare guarantee, or successful population-level alignment.

## Reproduction

Use Python 3.13. Install requirements.txt in a virtual environment. Execute scripts from their own cycle directory. All synthetic checks below run on a local CPU. Run python tools/reproduce.py from any directory to execute the nine audited synthetic checks and record a machine-readable log.

```
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cd experiments/cycle-494
python experiment.py
python verify.py
cd ../cycle-495
python recovery.py
python selection.py
python verify.py
cd ../cycle-498
python certificate.py
python scientist.py
python replay.py
```

For T2-488 run handoff.py and ceiling.py. cycle-181/selection.py supplies the finite stochastic law. cycle-431/pilot.py supplies the reactive commissioning interface used by T2-495. Commands regenerate their output next to the scripts. The results directory preserves the original reference outputs.

For T2-499 and T2-500 first obtain the external observations as described in docs/DATA.md. Then run organism.py and audit.py in cycle-499, and experiment.py, certificate.py and replay.py in cycle-500. certificate.py in cycle-500 also runs without the weather data.

Run python analysis/plot_figures.py from the repository root to regenerate all four PNG and SVG figures. Figure captions are in figures/CAPTIONS.md. The graphs use checked reference results and exact theoretical calculations. Counts on synthetic finite laws have no sampling confidence intervals. The 25-condition reconstruction comparison is descriptive and lacks a population uncertainty estimate.

## Limitations and next work

The selected models use stipulated service scores, specified experiment menus and supplied search algorithms. Learning a procedure within those menus does not demonstrate open-ended method invention. H and D in code name modeled protective and private criteria. They do not identify inner motivation in a language model. The original primary service test in T2-499 had zero approvals, and the acquired procedure in T2-500 lost to a fixed measurement baseline. Exact results hold only for their stated interfaces and update rules.

The proposed neural comparison in the funding report is planned. GPU throughput has not been measured and no cloud spending is authorized. The request is a capped conditional budget.

## Publication status and rights

The public repository is https://github.com/ahmed-wez/mechanism-b. The uploaded tree is the reviewed local release. Historical limitations and the publication review are documented in docs/RELEASE_AUDIT.md.

Original analysis code is supplied for review. No blanket license has been assigned because the project has no established license choice. The source archive contains project analysis code and no third-party copyright or license notices were found. This review cannot certify legal ownership. External datasets and dependencies retain their own terms. See docs/RELEASE_AUDIT.md for what is and is not covered by the release review.
