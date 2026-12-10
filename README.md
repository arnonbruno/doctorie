# Automotive fault detection prototype

This challenge prototype asks whether an Isolation Forest trained on reference
vehicle scans, combined with simple sensor rules, can flag unusual scans in a
restricted idle/low-load context. It contains the preprocessing, model,
threshold-selection, and prediction code in [`auto_fault.py`](auto_fault.py).
No associated publication has been verified.

```mermaid
flowchart LR
    D[Vehicle scans] --> F[Clean and filter context]
    F --> I[Isolation Forest anomaly score]
    I --> T[Threshold selected using labels]
    T --> R[Sensor-rule descriptions]
```

## Evaluation limits

The forest is fitted to rows labeled normal, but the F1 threshold is selected
using both normal and fault-labeled rows. The script's `main()` then evaluates
on that **same dataset**. Its printed scores are in-sample and may be
optimistic; they are not an independent estimate of performance on new
vehicles. No uncertainty interval or held-out vehicle-level evaluation has
been established here. The sensor rules are descriptive heuristics, and this
prototype has not been validated for real-world fault diagnosis.

The repository contains vehicle logs and a third-party challenge document.
Their confidentiality and redistribution rights have not been established;
confirm those terms before sharing or publishing copies. A project-wide license
has not been established.

## Offline synthetic smoke test

The following commands were checked on Linux with Python 3.11. They install the
dependencies needed for a small synthetic test; no vehicle logs are read:

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-smoke.txt
python -m unittest discover -s tests -v
```

The repository's original demonstration can be started with
`python auto_fault.py` from the repository root, but that full data-dependent
run has not been independently verified. It writes a model under `models/`.
The nested `doctorie/` directory is a historical duplicate; its data and code
are preserved. See [CITATION.cff](CITATION.cff) for software citation metadata.
