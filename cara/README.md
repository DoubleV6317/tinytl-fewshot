# Cara: TinyTL server experiments

This directory archives the completed `test11` experiments on an NVIDIA RTX A5500 server. There are **65 completed formal runs** and **4 separate one-epoch smoke checks**. The initial 30 runs finished on December 1, 2026 at 20:50:59 America/New_York; the additional 15 Aircraft depth runs finished at 23:43:43 the same evening. The 20 initialization-by-batch runs finished on December 2, 2026 at 14:25:14 America/New_York.

## What is included

- `runs/`: final test results, trainable-parameter checkpoints, configurations, and per-run training logs. Names ending in `-smoke` are smoke checks and are excluded from formal statistics.
- `provenance/paired-results.json`: three paired comparisons over seeds 0–4, with two-sided 93% t intervals. All three analyses are exploratory, without multiplicity correction.
- `provenance/pip-freeze.txt`, `environment.json`, and upstream commit records: the actual server environment and dependencies. These take precedence over the older root-level `requirements-lock.txt`.
- `provenance/LOCAL_BACKUP_MANIFEST.json`: paths, byte sizes, and SHA256 hashes for the server payload. `LOCAL_VERIFICATION.json` records successful verification after downloading it locally.
- `logs/`: launch metadata, stdout/stderr, preparation history, and the two-GPU controller logs. Preparation logs preserve an earlier failed duplicate download; the final dataset checksum passed before training.
- `server-prep/`: executed paired run lists, launchers, preparation code, and the analysis script. `01-aircraft-k10.csv` and `depth-lane-A.csv` / `depth-lane-B.csv` specify an additional LB/T3/T4 follow-up over seeds 5–9. Its 15 results, trainable checkpoints, logs, and paired summary are now included.
- `cache/`: original pretrained model, network configuration, deterministic quantization cache, and the TinyML license. `final_trainable.pth` alone is not a complete network.
- `upstream/`: the actual patched upstream source snapshot, excluding Git metadata. Commit identifiers and compatibility patches are included separately.
- `historical_results/`: the earlier experiment JSON records supplied to the server, kept separate from the new server runs.
- `project.pdf`: the project midterm report and planned experiments. `provenance/PDF_REQUIREMENTS_AUDIT.json` records the remaining items against section 6.

The official datasets, virtual environment, failed downloads, temporary locks, and redundant compressed download caches are excluded. The local `cara-local-backup.tar.gz` is also excluded because it duplicates the expanded payload and exceeds GitHub's regular-file size limit. Its checksum file remains as a reference to the local backup. The largest included individual file is under 24 MB.

## Experiments and findings

1. **C = S16–21, random versus imprinted classifier:** Aircraft k=10 and Flowers102 k=5, five paired seeds per setting, 20 formal runs total. Imprinting changes final test accuracy by **−0.060 pp** on Aircraft, with interval **[−0.814, +0.694] pp**, and by **+0.342 pp** on Flowers, with interval **[+0.164, +0.519] pp**. Aircraft does not show a clear benefit; this is not proof of exact equivalence.
2. **Flowers102 k=5, full TinyTL LB at batch 1 versus batch 8:** five paired seeds, 10 formal runs total. The difference is **+0.442 pp**, with interval **[+0.098, +0.787] pp**. Batch 1 uses learning rate `3e-4`, batch 8 uses `8e-4`: the comparison is between these two recipes, not an isolated causal effect of batch size. Batch 1 takes roughly five times longer per run.

The additional Aircraft k=10 LB/T3/T4 new-seed follow-up is complete and included as a separate 15-run cohort; do not pool its results automatically with older cohorts. New S16–21 results should not be pooled indiscriminately with older results from different software and hardware.

## Recompute the paired summaries

Analysis needs Python 3.11+ and SciPy, but no GPU, model weights, or datasets:

```bash
cd cara
python3.11 -m venv .analysis-venv
.analysis-venv/bin/python -m pip install scipy==1.14.1
.analysis-venv/bin/python server-prep/analyze_new_runs.py
```

The script verifies the result metadata and paired hashes before rewriting `provenance/paired-results.json`.

For retraining, provision the actual pinned environment, prepare the official datasets with `prepare.py` and `prepare_aircraft.py`, and use the selected manifest through `server-prep/run_manifest.py`. Its default mode only prints commands; `--execute` starts training. The preparation and completion markers in this archive describe the **original server**, not the state of a fresh checkout. The upstream snapshot has no `.git` directory, so do not run the archived bootstrap blindly over it: use the snapshot directly, or create a fresh upstream checkout at the recorded commits before applying the patches. No training runs automatically when this directory is cloned.

Memory figures in the older root-level measurement JSON files are historical RTX 3060 measurements. They are not new A5500 measurements or evidence of actual IoT-device RAM or energy use.

## Completed Aircraft depth follow-up (15 new runs)

See `provenance/depth-study-results.json`. Seeds 5–9 passed subset/head/code/environment pairing checks. Mean test top-1: LB **38.87%**, T3 **38.00%**, T4 **35.98%**. T3−T4 is **+2.016 pp**, with 93% interval **[+1.378,+2.654] pp**; all five seeds favor T3. T3−LB is **−0.870 pp**, with interval **[−2.076,+0.336] pp**: retention within 2pp remains unresolved. These are exploratory paired comparisons. The downloaded payload was verified using `provenance/DEPTH_BACKUP_MANIFEST.json` and `DEPTH_LOCAL_VERIFICATION.json`.

## Completed initialization-by-batch study (20 runs)

`fewshot_init.py`, `init_common.py`, and `server-prep/init-study.csv` implement Aircraft k5, LB, 2 module initializations × 2 batch sizes × 5 seeds = **20 completed formal runs**. All four groups use LR **3e-4**, 50 epochs, random classifier heads, and the same per-seed training images. Only lite residual modules are reset: the official He initialization is followed by zero final normalization scale. Backbone/head hashes and CPU RNG preservation are checked. The main contrast is `(reinit b1−b8) − (pretrained b1−b8)`. Fixed epochs give different step counts across batch sizes, so conclusions are specific to this protocol. A separate two-GPU launcher performs CPU integrity checks and two one-epoch smoke checks before formal runs. No automatic additional seeds or model-selection on test results.

Results are in `provenance/init-study-results.json`; all paired subset, classifier, backbone, adapter-initialization, and code/environment checks passed. Mean test top-1: pretrained b1 **24.98%**, pretrained b8 **25.43%**, reinitialized b1 **19.29%**, reinitialized b8 **16.81%**. Reinitialization reduces accuracy by **5.69 pp** at b1 and **8.62 pp** at b8. Within reinitialized modules, b1 exceeds b8 by **2.47 pp**, with a paired 93% interval **[1.81,3.13] pp**, and all five seeds favor b1. Thus this setup does not reproduce a new-initialization-specific batch-1 collapse. The interaction is **+2.92 pp**, with interval **[0.49,5.35] pp**; all contrasts are exploratory and unadjusted for multiplicity. Fixed 50 epochs mean **25,000 optimizer steps at b1 versus 3,150 at b8**. This is not evidence that b1 is universally preferable or a complete explanation of differences between published protocols. Download integrity is recorded in `INIT_BACKUP_MANIFEST.json` and `INIT_LOCAL_VERIFICATION.json`.
